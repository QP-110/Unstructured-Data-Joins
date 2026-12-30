"""Stage 6B Figure Polish & Upgrade Script (zero new experiments, zero API calls)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np


def pick_chinese_font() -> str:
    preferred = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Micro Hei", "STSong")
    available = {}
    for path in fm.findSystemFonts():
        try:
            available[fm.FontProperties(fname=path).get_name()] = path
        except Exception:
            continue
    for name in preferred:
        if name in available:
            return name
    return "DejaVu Sans"


def configure_style() -> str:
    font = pick_chinese_font()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return font


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_pdf(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[OK] wrote {out_path}")


def render_pet_es_r10(kit: Path, out_dir: Path) -> None:
    data = load_json(kit / "results_v6" / "calibrator_baselines_summary.json")
    runs = data["pet_five_split"]["methods"]["vector_anchor"]["per_seed"]
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    colors = ["#1d6996", "#e68a45", "#2ca02c", "#c44e52", "#8c564b"]
    for run, col in zip(runs, colors):
        hist = run["audit"]["es_r10_history"]
        best_ep = int(run["audit"]["best_epoch"])
        xs = list(range(len(hist)))
        ax.plot(xs, hist, marker="o", ms=4.2, lw=1.7, color=col, label=f"种子 {run['seed']} (最优第 {best_ep} 轮)")
        ax.scatter([best_ep], [hist[best_ep]], s=72, facecolors="none", edgecolors=col, linewidths=1.8, zorder=5)
    ax.axhline(runs[0]["audit"]["es_r10_history"][0], color="#64748b", ls="--", lw=1.0, label="零初始化恒等起点 (0.6254)")
    ax.set_xlabel("训练轮次 (Epoch)")
    ax.set_ylabel("独立早停分片 R@10")
    ax.set_title("Pet 主配置（Vector Anchor）五种子早停监控 R@10 收敛轨迹", pad=8)
    ax.set_ylim(0.58, 0.92)
    ax.grid(ls="--", alpha=0.28)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#cbd5e1", ncol=2, fontsize=8.5)
    fig.tight_layout()
    save_pdf(fig, out_dir / "fig_stage6_pet_es_r10.pdf")


def render_cub200_eval(kit: Path, out_dir: Path) -> None:
    data = load_json(kit / "results_v4" / "cub200_summary.json")
    ks = [1, 3, 5, 10, 20]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 4.1))
    styles = [
        ("raw_clip", "Raw CLIP", "#4c72b0", "o"),
        ("mlp_no_residual", "无残差 MLP", "#dd8452", "s"),
        ("wo_anchor", "w/o Anchor", "#55a868", "^"),
        ("vector_anchor", "Vector Anchor", "#c44e52", "D"),
    ]
    x_pos = np.arange(len(ks))
    for key, lbl, col, mk in styles:
        st = data["five_split"][key]["stats"]
        ys = [float(st[f"r{k}"]["mean"]) for k in ks]
        ax1.plot(x_pos, ys, marker=mk, ms=6, lw=1.9, color=col, label=lbl)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([str(k) for k in ks])
    ax1.set_ylim(0.0, 0.72)
    ax1.set_xlabel("候选预算 Top-k")
    ax1.set_ylabel("测试集候选召回率")
    ax1.set_title("(a) 五分片召回消融", pad=8)
    ax1.grid(ls="--", alpha=0.28)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#cbd5e1", fontsize=8.8)

    agg = data["unseen_species"]["aggregate"]
    mkeys = ["raw_clip", "wo_anchor", "vector_anchor"]
    mlbls = ["Raw CLIP", "w/o Anchor", "Vector Anchor"]
    x2 = np.arange(len(mkeys))
    w = 0.34
    ax2.bar(x2 - w / 2, [float(agg[k]["visible_r10"]["mean"]) for k in mkeys], width=w, color="#4c72b0", edgecolor="#2c3e50", lw=0.6, label="可见品种")
    ax2.bar(x2 + w / 2, [float(agg[k]["unseen_r10"]["mean"]) for k in mkeys], width=w, color="#e68a45", edgecolor="#2c3e50", lw=0.6, label="未见品种")
    ax2.set_xticks(x2); ax2.set_xticklabels(mlbls); ax2.set_ylim(0.0, 0.74)
    ax2.set_ylabel("R@10"); ax2.set_title("(b) 五折留类泛化", pad=8); ax2.grid(axis="y", ls="--", alpha=0.28)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#cbd5e1", fontsize=8.8)

    drifts = [float(agg[k]["unseen_mean_drift"]["mean"]) for k in mkeys]
    bars = ax3.bar(x2, drifts, width=0.52, color=["#8d9fb0", "#e07a5f", "#2a7b9b"], edgecolor="#2c3e50", lw=0.6)
    for b, val in zip(bars, drifts):
        ax3.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.4f}", ha="center", va="bottom", fontsize=9.0)
    ax3.set_xticks(x2); ax3.set_xticklabels(mlbls); ax3.set_ylim(0.0, 0.48)
    ax3.set_ylabel("平均余弦漂移"); ax3.set_title("(c) 未见品种几何漂移", pad=8); ax3.grid(axis="y", ls="--", alpha=0.28)
    ax3.text(0.5, 0.982, "漂移降低 72.6%\n配对检验 p=4.53e-05", transform=ax3.transAxes, ha="center", va="top", fontsize=8.8,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.92))
    fig.tight_layout(w_pad=2.0)
    save_pdf(fig, out_dir / "fig_v4_cub200_eval.pdf")


def render_ltt_pareto_fixed(kit: Path, out_dir: Path) -> None:
    data = load_json(kit / "results_v6" / "routing_upgrades_summary.json")
    ds_meta = [("dblp_acm", "DBLP-ACM", "#1b9e77", "o"), ("paws", "PAWS", "#d95f02", "s"), ("pet", "Oxford-IIIT Pet", "#7570b3", "^")]
    alphas = ("0.05", "0.10", "0.15", "0.20")
    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    for ds_key, label, color, marker in ds_meta:
        m = data["datasets"][ds_key]["mean"]["micro_ltt_fixed_overlap"]
        xs = [float(m[a]["review_rate"]) for a in alphas]
        ys = [max(float(m[a]["accept_fdr"]), float(m[a]["reject_fnr"])) for a in alphas]
        ax.plot(xs, ys, marker=marker, color=color, lw=2.0, ms=7, label=label)
        for idx, (a, xv, yv) in enumerate(zip(alphas, xs, ys)):
            if ds_key == "dblp_acm":
                ox, oy = (28, -4) if idx == 0 else (28, 6 if idx % 2 else -12)
            elif ds_key == "paws":
                ox, oy = (24, 0)
            else:
                ox, oy = (-42, 4)
            ax.annotate(f"α={a}", (xv, yv), xytext=(ox, oy), textcoords="offset points",
                        fontsize=8.2, color=color, arrowprops=dict(arrowstyle="-", color=color, lw=0.7, alpha=0.6))
    ax.axhline(0.05, color="#64748b", ls="--", lw=1.0, alpha=0.8, label="风险预算 α=0.05")
    ax.axhline(0.10, color="#94a3b8", ls=":", lw=1.1, alpha=0.9, label="风险预算 α=0.10")
    ax.set_xlabel("测试集复核率 (ReviewRate)")
    ax.set_ylabel("最大测试风险 max(Accept FDR, Reject FNR)")
    ax.set_title("固定 101 点网格修复交叠 FDR/FNR-LTT 风险—复核率扫频曲线", pad=10)
    ax.set_xlim(-0.04, 1.05); ax.set_ylim(-0.008, 0.185); ax.grid(ls="--", alpha=0.28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    fig.tight_layout()
    save_pdf(fig, out_dir / "fig_stage5_ltt_pareto.pdf")


def render_e2e_frontier_v6(kit: Path, out_dir: Path) -> None:
    real = load_json(kit / "results_v3" / "real_udf_e2e_v3.json")
    strong = load_json(kit / "results_v3" / "strong_baselines_v3.json")
    rb = load_json(kit / "results_v4" / "routing_baselines_summary.json")
    rt6 = load_json(kit / "results_v6" / "routing_upgrades_summary.json")
    styles = {
        "全复核 B0": ("o", "#4c72b0", 72, False),
        "原始特征 B1": ("X", "#dd8452", 68, False),
        "Cross-Encoder (本地)": ("s", "#17becf", 66, False),
        "Pop-FPR Guarded": ("^", "#c44e52", 70, False),
        "簇级 EB": ("v", "#55a868", 82, True),
        "微观 LTT (本文)": ("D", "#1f4e79", 72, False),
    }
    fig, axes = plt.subplots(1, 4, figsize=(13.8, 4.4), sharey=False)
    titles = {
        "dblp_acm": ("DBLP-ACM", (0.90, 0.99), [0, 1e4, 1e5]),
        "paws": ("PAWS", (0.30, 0.48), [0, 1e4, 1e5, 1e6]),
        "walmart_amazon": ("Walmart-Amazon", (0.72, 0.96), [0, 1e4, 1e5]),
        "pet": ("Oxford-IIIT Pet (全测试集)", (0.48, 0.72), [0, 1e4, 1e5, 1e6]),
    }
    for ax, ds_key in zip(axes, ["dblp_acm", "paws", "walmart_amazon", "pet"]):
        title, ylim, xticks = titles[ds_key]
        ax.set_title(title, pad=8)
        if ds_key != "pet":
            rows = real["datasets"][ds_key]["per_seed"]
            b0_tok = float(np.mean([r["b0_tokens"] for r in rows]))
            b0_f1 = float(np.mean([r["b0"]["f1"] for r in rows]))
            b1_tok = float(np.mean([r["clean_b1_tokens"] for r in rows]))
            b1_f1 = float(np.mean([r["clean_b1_empirical_proxy"]["f1"] for r in rows]))
            ce_f1 = float(strong["mean"]["cross_encoder"][ds_key]["f1"]) if "mean" in strong else float(strong["datasets"][ds_key]["mean"]["f1"])
            ds_rb = rb["datasets"][ds_key]["mean"]
            ds_rt6 = rt6["datasets"][ds_key]["mean"]
            pts = [
                ("全复核 B0", b0_tok, b0_f1),
                ("原始特征 B1", b1_tok, b1_f1),
                ("Cross-Encoder (本地)", 0.0, ce_f1),
                ("Pop-FPR Guarded", float(ds_rt6["pop_fpr_guarded"]["0.05"]["review_tokens"]), float(ds_rt6["pop_fpr_guarded"]["0.05"]["f1"])),
                ("簇级 EB", float(ds_rb["cluster_eb_select"]["0.05"]["review_tokens"]), float(ds_rb["cluster_eb_select"]["0.05"]["f1"])),
                ("微观 LTT (本文)", float(ds_rb["micro_fdr_fnr_ltt"]["0.05"]["review_tokens"]), float(ds_rb["micro_fdr_fnr_ltt"]["0.05"]["f1"])),
            ]
            for label, xx, yy in pts:
                mk, col, sz, hollow = styles[label]
                if hollow:
                    ax.scatter(xx, yy, marker=mk, facecolors="none", edgecolors=col, s=sz, linewidths=1.8, zorder=5)
                else:
                    ax.scatter(xx, yy, marker=mk, color=col, s=sz, edgecolors="#1e293b", linewidths=0.5, zorder=4)
        else:
            audit = rt6["pet_vlm_token_audit"]
            b0_tok, ours_tok = float(audit["b0_net_effective_tokens"]), float(audit["ours_net_effective_tokens"])
            ax.scatter(b0_tok, 0.5331, marker="o", color="#4c72b0", s=78, edgecolors="#1e293b", lw=0.6, zorder=4)
            ax.scatter(ours_tok, 0.6540, marker="D", color="#1f4e79", s=78, edgecolors="#1e293b", lw=0.6, zorder=5)
            ax.annotate("B0: 0.5331", (b0_tok, 0.5331), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=8.5, color="#334155")
            ax.annotate("本文: 0.6540\n(-6.78% Token)", (ours_tok, 0.6540), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8.5, color="#1f4e79", fontweight="bold")
        ax.set_xscale("symlog", linthresh=5000); ax.set_xticks(xticks); ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlim(left=-700, right=b0_tok * 10 if ds_key == "pet" else None); ax.set_ylim(*ylim); ax.set_xlabel("净有效远程 Token"); ax.grid(ls="--", alpha=0.28)
    axes[0].set_ylabel("端到端 F1")
    handles = [
        plt.Line2D([], [], marker=mk, color="none" if hollow else col, markeredgecolor=col if hollow else "#1e293b",
                   markeredgewidth=1.6 if hollow else 0.5, linestyle="None", markersize=7.5, label=lbl)
        for lbl, (mk, col, _, hollow) in styles.items()
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=6, frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    save_pdf(fig, out_dir / "fig_stage5_e2e_frontier.pdf")


def render_ann_scaling_v6(kit: Path, out_dir: Path) -> None:
    data = load_json(kit / "results_v3" / "ann_pipeline_v3.json")
    sizes = [int(s) for s in data["scale"]["sizes"]]
    configs = [(None, "精确矩阵 (CUDA)", "#2c3e50", "o", "--"), (32, "HNSW (ef=32)", "#9467bd", "v", "-"),
               (64, "HNSW (ef=64)", "#e68a45", "^", "-"), (128, "HNSW (ef=128)", "#2ca02c", "s", "-"), (256, "HNSW (ef=256)", "#1d6996", "D", "-")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3))
    min_rec = 1.0; lat_exact_500k = lat_256_500k = None
    for ef, label, color, marker, ls in configs:
        lats, lat_stds, recs, rec_stds = [], [], [], []
        for n in sizes:
            gkey = f"n{n}_exact_matrix" if ef is None else f"n{n}_ef{ef}"
            q = data["scale"]["aggregate_details"][gkey]
            lats.append(float(q["query_latency_ms_per_query"]["mean"])); lat_stds.append(float(q["query_latency_ms_per_query"]["sample_std"]))
            recs.append(float(q["ann_recall_at_10"]["mean"])); rec_stds.append(float(q["ann_recall_at_10"]["sample_std"]))
            min_rec = min(min_rec, recs[-1])
        if ef is None: lat_exact_500k = lats[-1]
        if ef == 256: lat_256_500k = lats[-1]
        ax1.errorbar(sizes, lats, yerr=lat_stds, marker=marker, ls=ls, color=color, capsize=3, lw=1.7, ms=5.5, label=label)
        ax2.errorbar(sizes, recs, yerr=rec_stds, marker=marker, ls=ls, color=color, capsize=3, lw=1.7, ms=5.5, label=label)
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlabel("向量库规模 N (对数坐标)"); ax1.set_ylabel("单查询平均延迟 (ms，对数坐标)")
    ax1.set_title("(a) 单查询检索延迟扩展曲线", pad=8); ax1.grid(which="both", ls="--", alpha=0.25)
    if lat_exact_500k and lat_256_500k:
        ax1.annotate(f"500k: 加速 {lat_exact_500k/lat_256_500k:.2f}×", xy=(sizes[-1], lat_256_500k),
                     xytext=(sizes[-2]*0.45, lat_256_500k*2.2), arrowprops=dict(arrowstyle="->", color="#1d6996", lw=1.1),
                     fontsize=8.8, color="#1d6996", fontweight="bold")
    ax2.set_xscale("log"); ax2.set_xlabel("向量库规模 N (对数坐标)"); ax2.set_ylabel("相对精确 Top-10 近邻召回率")
    ax2.set_ylim(max(0.0, min_rec - 0.06), 1.025); ax2.set_title("(b) 近邻召回率扩展曲线", pad=8); ax2.grid(ls="--", alpha=0.28)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="#cbd5e1")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="#cbd5e1")
    fig.tight_layout(w_pad=2.2)
    save_pdf(fig, out_dir / "fig_stage5_ann_scaling.pdf")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    out_dir = args.output_dir or (args.kit.parent / "thesis" / "figure" / "v4")
    font = configure_style()
    print(f"[INFO] font={font}, kit={args.kit}, out={out_dir}")
    render_pet_es_r10(args.kit, out_dir)
    render_cub200_eval(args.kit, out_dir)
    render_ltt_pareto_fixed(args.kit, out_dir)
    render_e2e_frontier_v6(args.kit, out_dir)
    render_ann_scaling_v6(args.kit, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

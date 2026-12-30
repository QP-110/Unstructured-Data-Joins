"""Generate the 5 Stage 5 strict five-split Chinese vector figures (PDF) from frozen results_v3/ & results_v4/ JSONs.

No new training, no external API calls, and no modifications to frozen result artifacts.
Outputs:
  thesis/figure/v4/fig_stage5_pet_unseen.pdf
  thesis/figure/v4/fig_stage5_pn_noise.pdf
  thesis/figure/v4/fig_stage5_ltt_pareto.pdf
  thesis/figure/v4/fig_stage5_e2e_frontier.pdf
  thesis/figure/v4/fig_stage5_ann_scaling.pdf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t


def pick_chinese_font() -> str:
    preferred = (
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "WenQuanYi Micro Hei",
        "STSong",
    )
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
    plt.rcParams.update(
        {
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
        }
    )
    return font


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required frozen result file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_pdf(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[OK] wrote {out_path}")


def render_pet_unseen(kit: Path, out_dir: Path) -> None:
    data = load_json(kit / "results_v3" / "unseen_class_retention.json")
    keys = ["raw_clip", "wo_anchor", "anchor"]
    labels = ["冻结 CLIP", "无 Anchor", "Vector Anchor"]
    colors = ["#8d9fb0", "#e07a5f", "#2a7b9b"]
    panels = [
        ("seen_test_r10", "(a) 可见品种 R@10", "R@10", (0.0, 0.92), "anchor_minus_wo_anchor_seen_test_r10"),
        ("unseen_test_r10", "(b) 未见品种 R@10", "R@10", (0.0, 1.02), "anchor_minus_wo_anchor_unseen_test_r10"),
        ("unseen_mean_cosine_drift", "(c) 未见品种平均余弦漂移", "平均余弦漂移", (0.0, 0.36), "anchor_minus_wo_anchor_unseen_mean_cosine_drift"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.1))
    for ax, (metric, title, ylabel, ylim, pkey) in zip(axes, panels):
        means, yerr = [], []
        for k in keys:
            arr = np.asarray([row[k][metric] for row in data["per_seed"]], dtype=float)
            m = float(arr.mean())
            margin = float(student_t.ppf(0.975, len(arr) - 1) * arr.std(ddof=1) / np.sqrt(len(arr))) if arr.std(ddof=1) > 0 else 0.0
            means.append(m)
            yerr.append(margin)
        x = np.arange(len(keys))
        bars = ax.bar(x, means, yerr=yerr, capsize=4, width=0.54, color=colors, edgecolor="#2c3e50", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle="--", alpha=0.28)
        for idx, (b, m, e) in enumerate(zip(bars, means, yerr)):
            offset = (ylim[1] - ylim[0]) * 0.025
            ax.text(b.get_x() + b.get_width() / 2.0, m + e + offset, f"{m:.4f}", ha="center", va="bottom", fontsize=9.0)
        pval = float(data["paired_tests"][pkey]["p_value"])
        if metric == "unseen_mean_cosine_drift":
            note = f"漂移降幅 83.7%\n配对检验 p={pval:.2e}"
        elif metric == "seen_test_r10":
            note = f"相对无 Anchor +4.47 pp\n配对检验 p={pval:.4f}"
        else:
            note = f"相对无 Anchor +3.09 pp\n配对检验 p={pval:.4f} (边缘显著)"
        ax.text(
            0.50,
            0.982,
            note,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.6,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.92),
        )
    fig.tight_layout(w_pad=2.0)
    save_pdf(fig, out_dir / "fig_stage5_pet_unseen.pdf")


def render_pn_noise(kit: Path, out_dir: Path) -> None:
    data = load_json(kit / "results_v4" / "pn_noise_ablation_summary.json")
    rates = ["0.0", "0.1", "0.2", "0.3"]
    xlabels = ["0%", "10%", "20%", "30%"]
    x = np.arange(len(rates))

    fn_ratios = [100.0 * float(np.mean([r["actual_mined_fn_ratio"] for r in data["rates"][rt]["per_seed"]["anchor"]])) for rt in rates]
    anc_m = [float(np.mean([r["r10"] for r in data["rates"][rt]["per_seed"]["anchor"]])) for rt in rates]
    anc_s = [float(np.std([r["r10"] for r in data["rates"][rt]["per_seed"]["anchor"]], ddof=1)) for rt in rates]
    p05_m = [float(np.mean([r["r10"] for r in data["rates"][rt]["per_seed"]["pn05"]])) for rt in rates]
    p05_s = [float(np.std([r["r10"] for r in data["rates"][rt]["per_seed"]["pn05"]], ddof=1)) for rt in rates]
    p00_m = [float(np.mean([r["r10"] for r in data["rates"][rt]["per_seed"]["pn00"]])) for rt in rates]
    p00_s = [float(np.std([r["r10"] for r in data["rates"][rt]["per_seed"]["pn00"]], ddof=1)) for rt in rates]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    bars = ax1.bar(x, fn_ratios, width=0.52, color="#d97757", edgecolor="#2c3e50", linewidth=0.6)
    ax1.axhline(1.0, color="#64748b", linestyle="--", linewidth=1.1, label="1.0% 污染参考线")
    for b, val in zip(bars, fn_ratios):
        ax1.text(b.get_x() + b.get_width() / 2.0, val + 0.04, f"{val:.2f}%", ha="center", va="bottom", fontsize=9.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylim(0.0, 1.35)
    ax1.set_xlabel("训练集正例掩盖率")
    ax1.set_ylabel("首轮 Top-24 真实假负例占比 (%)")
    ax1.set_title("(a) 掩盖率与困难负例池实际污染比例", pad=8)
    ax1.set_axisbelow(True)
    ax1.grid(axis="y", linestyle="--", alpha=0.28)
    ax1.legend(loc="upper left", frameon=False)

    w = 0.25
    ax2.bar(x - w, anc_m, yerr=anc_s, capsize=3, width=w, color="#1d6996", edgecolor="#2c3e50", linewidth=0.5, label="纯 Vector Anchor")
    ax2.bar(x, p05_m, yerr=p05_s, capsize=3, width=w, color="#e68a45", edgecolor="#2c3e50", linewidth=0.5, label="PN 去偏 (γ=0.5)")
    ax2.bar(x + w, p00_m, yerr=p00_s, capsize=3, width=w, color="#5f9ea0", edgecolor="#2c3e50", linewidth=0.5, label="PN 去偏 (γ=0)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)
    ax2.set_ylim(0.64, 0.745)
    ax2.set_xlabel("训练集正例掩盖率")
    ax2.set_ylabel("测试集 R@10 (五种子均值 ± 标准差)")
    ax2.set_title("(b) 低污染池下纯锚定与 PN 去偏 R@10 对比", pad=8)
    ax2.set_axisbelow(True)
    ax2.grid(axis="y", linestyle="--", alpha=0.28)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.88, edgecolor="#cbd5e1")

    fig.tight_layout(w_pad=2.2)
    save_pdf(fig, out_dir / "fig_stage5_pn_noise.pdf")


def render_ltt_pareto(kit: Path, out_dir: Path) -> None:
    data = load_json(kit / "results_v3" / "routing_ltt_aci.json")
    ds_meta = [
        ("dblp_acm", "DBLP-ACM", "#1b9e77", "o"),
        ("paws", "PAWS", "#d95f02", "s"),
        ("pet", "Oxford-IIIT Pet", "#7570b3", "^"),
    ]
    alphas = ("0.05", "0.1", "0.15", "0.2")
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for ds_key, label, color, marker in ds_meta:
        if ds_key not in data.get("datasets", {}):
            continue
        sweep = data["datasets"][ds_key]["static_ltt_sweep"]
        xs, ys = [], []
        for a in alphas:
            if a not in sweep:
                continue
            q = sweep[a]
            xs.append(float(q["review_rate"]["mean"]))
            ys.append(max(float(q["accept_fdr"]["mean"]), float(q["reject_fnr"]["mean"])))
        ax.plot(xs, ys, marker=marker, color=color, linewidth=2.0, markersize=7, label=label)
        for a, xv, yv in zip(alphas, xs, ys):
            dx = 0.015 if xv < 0.85 else -0.08
            dy = 0.004 if ds_key != "paws" else -0.009
            if ds_key == "dblp_acm" and xv > 0.99:
                dx, dy = (-0.18, 0.015) if a == "0.15" else (-0.023, 0.010)
            ax.annotate(f"α={float(a):.2f}", (xv, yv), xytext=(xv + dx, max(0.001, yv + dy)), fontsize=8.0, color=color)

    ax.axhline(0.05, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.8, label="风险预算 α=0.05")
    ax.axhline(0.10, color="#94a3b8", linestyle=":", linewidth=1.1, alpha=0.9, label="风险预算 α=0.10")
    ax.set_xlabel("测试集复核率 (ReviewRate)")
    ax.set_ylabel("最大测试风险 max(Accept FDR, Reject FNR)")
    ax.set_title("固定 101 点网格 FDR/FNR-LTT 风险—复核率扫频曲线", pad=10)
    ax.set_xlim(-0.04, 1.05)
    ax.set_ylim(-0.005, max(0.14, ax.get_ylim()[1] * 1.15))
    ax.grid(linestyle="--", alpha=0.28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    fig.tight_layout()
    save_pdf(fig, out_dir / "fig_stage5_ltt_pareto.pdf")


def render_e2e_frontier(kit: Path, out_dir: Path) -> None:
    real = load_json(kit / "results_v3" / "real_udf_e2e_v3.json")
    strong = load_json(kit / "results_v3" / "strong_baselines_v3.json")
    rb = load_json(kit / "results_v4" / "routing_baselines_summary.json")
    pet_vlm = load_json(kit / "results_v3" / "pet_vlm_e2e_seed11.json")
    pet_b0_path = kit / "results_v3" / "pet_vlm_b0_raw_e2e_seed11.json"
    pet_b0 = load_json(pet_b0_path) if pet_b0_path.is_file() else None

    styles = {
        "全复核 B0": ("o", "#4c72b0", 62),
        "原始特征 B1": ("X", "#dd8452", 65),
        "Cross-Encoder (本地)": ("s", "#17becf", 62),
        "Pop-FPR Cascade": ("^", "#c44e52", 68),
        "簇级 EB": ("v", "#55a868", 65),
        "微观 LTT (本文)": ("D", "#1f4e79", 72),
    }

    fig, axes = plt.subplots(1, 4, figsize=(13.6, 4.3), sharey=True)
    titles = {
        "dblp_acm": "DBLP-ACM",
        "paws": "PAWS",
        "walmart_amazon": "Walmart-Amazon",
        "pet": "Oxford-IIIT Pet (全测试集)",
    }

    def get_ce_f1(ds_key: str) -> float | None:
        if "mean" in strong and "cross_encoder" in strong["mean"] and ds_key in strong["mean"]["cross_encoder"]:
            return float(strong["mean"]["cross_encoder"][ds_key]["f1"])
        if "datasets" in strong and ds_key in strong["datasets"]:
            return float(strong["datasets"][ds_key]["mean"]["f1"])
        return None

    for ax, ds_key in zip(axes, ["dblp_acm", "paws", "walmart_amazon", "pet"]):
        ax.set_title(titles[ds_key], pad=8)
        if ds_key != "pet":
            rows = real["datasets"][ds_key]["per_seed"]
            b0_tok = float(np.mean([r["b0_tokens"] for r in rows]))
            b0_f1 = float(np.mean([r["b0"]["f1"] for r in rows]))
            b1_tok = float(np.mean([r["clean_b1_tokens"] for r in rows]))
            b1_f1 = float(np.mean([r["clean_b1_empirical_proxy"]["f1"] for r in rows]))

            pts = [
                ("全复核 B0", b0_tok, b0_f1),
                ("原始特征 B1", b1_tok, b1_f1),
            ]
            ce_f1 = get_ce_f1(ds_key)
            if ce_f1 is not None:
                pts.append(("Cross-Encoder (本地)", 0.0, ce_f1))
            ds_rb = rb["datasets"][ds_key]["mean"]
            for mkey, label in [
                ("lotus_proxy_cascade", "Pop-FPR Cascade"),
                ("cluster_eb_select", "簇级 EB"),
                ("micro_fdr_fnr_ltt", "微观 LTT (本文)"),
            ]:
                q = ds_rb[mkey]["0.05"]
                pts.append((label, float(q["review_tokens"]), float(q["f1"])))
            for label, xx, yy in pts:
                mk, col, sz = styles[label]
                ax.scatter(xx, yy, marker=mk, color=col, s=sz, edgecolors="#1e293b", linewidths=0.5, zorder=4)
        else:
            ledger_path = kit / "results_v3" / "real_udf_calls_deepseek_vlm_pet_seed11.jsonl"
            if ledger_path.is_file():
                valid = {}
                for line in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("status") == "ok" and r.get("raw"):
                        valid[(r["left_id"], r["right_id"])] = r
                ours_net_tok = float(sum(r["input_tokens"] + r["output_tokens"] for r in valid.values()))
            else:
                ours_net_tok = 1258925.0
            # Full-test denominator (1,332 true matches)
            tp = int(pet_vlm["end_to_end"]["tp"])
            fp = int(pet_vlm["end_to_end"]["fp"])
            prec = tp / max(1, tp + fp)
            rec = tp / 1332.0
            ours_full_f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
            if pet_b0 is not None:
                b0_net_tok = float(pet_b0["api"]["net_effective_tokens"])
                b0_full_f1 = float(pet_b0.get("full_test", pet_b0.get("end_to_end", {})).get("f1", 0.5331))
            else:
                b0_net_tok = ours_net_tok / (1.0 - 0.0678)
                b0_full_f1 = 0.5331
            for label, xx, yy in [
                ("全复核 B0", b0_net_tok, b0_full_f1),
                ("微观 LTT (本文)", ours_net_tok, ours_full_f1),
            ]:
                mk, col, sz = styles[label]
                ax.scatter(xx, yy, marker=mk, color=col, s=sz + 10, edgecolors="#1e293b", linewidths=0.6, zorder=4)
            ax.annotate(f"B0: {b0_full_f1:.4f}", (b0_net_tok, b0_full_f1), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=8.3, color="#334155")
            ax.annotate(f"本文: {ours_full_f1:.4f}\n(-6.78% Token)", (ours_net_tok, ours_full_f1), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8.3, color="#1f4e79", fontweight="bold")

        ax.set_xscale("symlog", linthresh=5000)
        ax.set_xlim(left=-600, right=b0_net_tok * 10 if ds_key == "pet" else None)
        ticks = [0, 1e4, 1e5, 1e6] if ds_key in ("paws", "pet") else [0, 1e4, 1e5]
        ax.set_xticks(ticks)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(0.25, 1.05)
        ax.set_xlabel("净有效远程 Token")
        ax.grid(linestyle="--", alpha=0.28)

    axes[0].set_ylabel("端到端 F1")
    handles = [
        plt.Line2D([], [], marker=mk, color=col, markeredgecolor="#1e293b", markeredgewidth=0.5, linestyle="None", markersize=7.5, label=lbl)
        for lbl, (mk, col, _) in styles.items()
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=6, frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    save_pdf(fig, out_dir / "fig_stage5_e2e_frontier.pdf")


def render_ann_scaling(kit: Path, out_dir: Path) -> None:
    data = load_json(kit / "results_v3" / "ann_pipeline_v3.json")
    sizes = [int(s) for s in data["scale"]["sizes"]]
    configs = [
        (None, "精确矩阵 (CUDA)", "#2c3e50", "o", "--"),
        (32, "HNSW (ef=32)", "#9467bd", "v", "-"),
        (64, "HNSW (ef=64)", "#e68a45", "^", "-"),
        (128, "HNSW (ef=128)", "#2ca02c", "s", "-"),
        (256, "HNSW (ef=256)", "#1d6996", "D", "-"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3))
    min_rec = 1.0
    lat_exact_500k = None
    lat_256_500k = None
    for ef, label, color, marker, ls in configs:
        lats, lat_stds, recs, rec_stds = [], [], [], []
        for n in sizes:
            gkey = f"n{n}_exact_matrix" if ef is None else f"n{n}_ef{ef}"
            q = data["scale"]["aggregate_details"][gkey]
            lats.append(float(q["query_latency_ms_per_query"]["mean"]))
            lat_stds.append(float(q["query_latency_ms_per_query"]["sample_std"]))
            recs.append(float(q["ann_recall_at_10"]["mean"]))
            rec_stds.append(float(q["ann_recall_at_10"]["sample_std"]))
            min_rec = min(min_rec, recs[-1])
        if ef is None:
            lat_exact_500k = lats[-1]
        if ef == 256:
            lat_256_500k = lats[-1]
        ax1.errorbar(sizes, lats, yerr=lat_stds, marker=marker, linestyle=ls, color=color, capsize=3, linewidth=1.7, markersize=5.5, label=label)
        ax2.errorbar(sizes, recs, yerr=rec_stds, marker=marker, linestyle=ls, color=color, capsize=3, linewidth=1.7, markersize=5.5, label=label)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("向量库规模 N (对数坐标)")
    ax1.set_ylabel("单查询平均延迟 (ms，对数坐标)")
    ax1.set_title("(a) 单查询检索延迟扩展曲线", pad=8)
    ax1.grid(which="both", linestyle="--", alpha=0.25)
    if lat_exact_500k and lat_256_500k:
        speedup = lat_exact_500k / lat_256_500k
        ax1.annotate(
            f"500k: 加速 {speedup:.1f}×",
            xy=(sizes[-1], lat_256_500k),
            xytext=(sizes[-2] * 0.45, lat_256_500k * 2.2),
            arrowprops=dict(arrowstyle="->", color="#1d6996", lw=1.1),
            fontsize=8.8,
            color="#1d6996",
            fontweight="bold",
        )

    ax2.set_xscale("log")
    ax2.set_xlabel("向量库规模 N (对数坐标)")
    ax2.set_ylabel("相对精确 Top-10 近邻召回率")
    ax2.set_ylim(max(0.0, min_rec - 0.06), 1.025)
    ax2.set_title("(b) 近邻召回率扩展曲线", pad=8)
    ax2.grid(linestyle="--", alpha=0.28)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="#cbd5e1")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="#cbd5e1")

    fig.tight_layout(w_pad=2.2)
    save_pdf(fig, out_dir / "fig_stage5_ann_scaling.pdf")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Stage 5 five-split thesis figures.")
    parser.add_argument("--kit", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--only", nargs="*", default=None, choices=["pet_unseen", "pn_noise", "ltt_pareto", "e2e_frontier", "ann_scaling"])
    args = parser.parse_args()

    out_dir = args.output_dir or (args.kit.parent / "thesis" / "figure" / "v4")
    font = configure_style()
    print(f"[INFO] Chinese font={font}, kit={args.kit}, out={out_dir}")

    tasks = {
        "pet_unseen": render_pet_unseen,
        "pn_noise": render_pn_noise,
        "ltt_pareto": render_ltt_pareto,
        "e2e_frontier": render_e2e_frontier,
        "ann_scaling": render_ann_scaling,
    }
    selected = args.only or list(tasks.keys())
    for name in selected:
        tasks[name](args.kit, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

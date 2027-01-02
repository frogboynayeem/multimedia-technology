"""Publication-grade v2 figures generated strictly from saved CSV/JSON outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "figure.dpi": 200,
    "savefig.dpi": 220,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
})

INK = "#111827"
BLUE = "#1E40AF"
CRIMSON = "#B91C1C"
EMERALD = "#15803D"
AMBER = "#B45309"
SLATE = "#475569"
GRID = "#E2E8F0"


def classify_family(cid: str) -> str:
    if cid == "ref_wav":
        return "reference"
    if cid.startswith(("opus_", "mp3_", "aac_")):
        return "traditional"
    if cid.startswith("clearvoice"):
        return "enhancer"
    return "neural"


def nice_label(cid: str) -> str:
    mapping = {
        "ref_wav": "Original WAV",
        "opus_6k": "Opus 6k",
        "opus_12k": "Opus 12k",
        "opus_24k": "Opus 24k",
        "mp3_12k": "MP3 12k (8k*)",
        "mp3_24k": "MP3 24k",
        "mp3_48k": "MP3 48k",
        "aac_16k": "AAC 16k",
        "aac_32k": "AAC 32k",
        "encodec_1.5k": "EnCodec 1.5k",
        "encodec_3.0k": "EnCodec 3.0k",
        "encodec_6.0k": "EnCodec 6.0k",
        "encodec_12.0k": "EnCodec 12k",
        "wavtok_0.9k": "WavTokenizer 0.9k",
        "dac_6.0k": "DAC 6.0k",
        "snac_0.98k": "SNAC 0.98k",
        "mimi_1.1k": "Mimi 1.1k",
        "clearvoice_frcrn": "ClearerVoice FRCRN",
        "abl_ref": "Unmodified",
        "abl_resample_24k": "Resample 16→24→16k",
        "abl_resample_8k": "Resample 16→8→16k",
        "abl_lowpass_7k": "Low-pass 7 kHz",
        "abl_lowpass_6k": "Low-pass 6 kHz",
        "abl_lowpass_4k": "Low-pass 4 kHz",
        "abl_rand_phase": "Random STFT phase",
        "abl_griffin_lim": "Griffin-Lim (32 iters)",
        "noisy_pink_10db": "Pink noise 10 dB",
        "noisy_pink_0db": "Pink noise 0 dB",
    }
    return mapping.get(cid, cid)


def plot_causal_ablations(abl_csv: Path, out_path: Path) -> None:
    if not abl_csv.exists():
        return
    df = pd.read_csv(abl_csv)
    order = [
        "abl_ref", "abl_resample_24k", "abl_resample_8k",
        "abl_lowpass_7k", "abl_lowpass_6k", "abl_lowpass_4k",
        "noisy_pink_10db", "noisy_pink_0db",
        "abl_griffin_lim", "abl_rand_phase",
    ]
    rows = []
    for cid in order:
        sub = df[df["condition"] == cid]
        if len(sub) == 0:
            continue
        wm = sub[sub["is_watermarked"] == 1]
        ctrl = sub[sub["is_watermarked"] == 0]
        rows.append({
            "label": nice_label(cid),
            "cid": cid,
            "pos": float(wm["det_score"].mean()),
            "neg": float(ctrl["det_score"].mean()),
            "ber": float(wm["ber"].mean()),
            "pesq": float(wm["pesq"].dropna().mean()),
            "stoi": float(wm["stoi"].dropna().mean()),
        })
    sdf = pd.DataFrame(rows)
    y = np.arange(len(sdf))
    colors = [
        CRIMSON if c in ("abl_rand_phase", "abl_griffin_lim") else (AMBER if c.startswith("noisy_") else BLUE)
        for c in sdf["cid"]
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.9), sharey=True)
    panels = [
        ("pos", "AudioSeal Mean Det. Prob. (WM)", (0, 1.20)),
        ("ber", "16-bit Payload BER (lower = intact)", (0, 0.43)),
        ("pesq", "Wideband PESQ (higher = cleaner)", (0.8, 5.05)),
    ]
    for ax, (col, title, xlim) in zip(axes, panels):
        vals = sdf[col].to_numpy()
        ax.barh(y, vals, color=colors, height=0.66, edgecolor="white", linewidth=0.6)
        for yi, v in zip(y, vals):
            fmt = f"{v:.3f}" if col != "pesq" else f"{v:.2f}"
            ax.text(v + (xlim[1] - xlim[0]) * 0.015, yi, fmt, va="center", fontsize=8.0, color=INK)
        ax.set_title(title, pad=10, color=INK)
        ax.set_xlim(*xlim)
        ax.grid(True, axis="x", color=GRID, linestyle="-", linewidth=0.8)
        ax.set_axisbelow(True)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(sdf["label"], fontsize=9.0, color=INK)
    axes[0].invert_yaxis()

    handles = [
        plt.Rectangle((0, 0), 1, 1, fc=BLUE, label="Resampling / Bandwidth (no phase loss)"),
        plt.Rectangle((0, 0), 1, 1, fc=AMBER, label="Additive 1/f Pink Noise"),
        plt.Rectangle((0, 0), 1, 1, fc=CRIMSON, label="Phase Regeneration (original magnitude as target)"),
    ]
    fig.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=8.8)
    fig.suptitle("Isolated Causal Ablations on AudioSeal (LibriSpeech test-clean, n=50 speaker-disjoint pairs)", fontsize=12.4, fontweight="bold", color=INK, y=1.02)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_cross_watermark_heatmap(summary_csv: Path, out_path: Path) -> None:
    if not summary_csv.exists():
        return
    df = pd.read_csv(summary_csv)
    tdf = df[df["split"] == "test-clean"].copy()
    if len(tdf) == 0:
        return
    piv_tpr = tdf.pivot(index="condition", columns="watermark", values="tpr_pooled")
    piv_fpr = tdf.pivot(index="condition", columns="watermark", values="fpr_pooled")
    # Sort rows by family then bitrate
    kbps_map = tdf.groupby("condition")["actual_kbps"].mean().to_dict()
    row_order = sorted(
        piv_tpr.index.tolist(),
        key=lambda c: ({"reference": 0, "traditional": 1, "enhancer": 2, "neural": 3}[classify_family(c)], -kbps_map.get(c, 0)),
    )
    piv_tpr = piv_tpr.reindex(row_order)
    piv_fpr = piv_fpr.reindex(row_order)

    annot = np.empty(piv_tpr.shape, dtype=object)
    for i in range(piv_tpr.shape[0]):
        for j in range(piv_tpr.shape[1]):
            tv = piv_tpr.iloc[i, j]
            fv = piv_fpr.iloc[i, j]
            if pd.isna(tv):
                annot[i, j] = "—"
            else:
                annot[i, j] = f"{tv:.2f}\n(FPR {fv:.2f})"

    n_wm = len(piv_tpr.columns)
    fig, ax = plt.subplots(figsize=(max(6.2, 2.2 * n_wm + 2.4), 0.48 * len(row_order) + 1.8))
    sns.heatmap(
        piv_tpr.to_numpy(dtype=np.float64),
        annot=annot,
        fmt="",
        cmap="RdYlGn",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.8,
        linecolor="white",
        xticklabels=[c.capitalize() for c in piv_tpr.columns],
        yticklabels=[f"{nice_label(c)} ({kbps_map.get(c, 0):.1f}k)" for c in row_order],
        cbar_kws={"label": "TPR @ 1% FPR (pooled dev-clean threshold)"},
        ax=ax,
    )
    ax.set_title("Cross-Watermark Survival Matrix: TPR (and Measured Test FPR)", pad=12, color=INK)
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_sensitivity(summary_csv: Path, wm_name: str, out_path: Path) -> None:
    if not summary_csv.exists():
        return
    df = pd.read_csv(summary_csv)
    sub = df[(df["split"] == "test-clean") & (df["watermark"] == wm_name)].copy()
    if len(sub) == 0:
        return
    sub = sub.sort_values("actual_kbps", ascending=True).reset_index(drop=True)
    y = np.arange(len(sub))
    h = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 0.42 * len(sub) + 1.9), sharey=True)
    for ax, metrics, title in (
        (ax1, [("tpr_pooled", "Pooled", BLUE), ("tpr_clean", "Clean-only", AMBER), ("tpr_percond", "Per-condition", EMERALD)], f"{wm_name.capitalize()} — Measured Test TPR"),
        (ax2, [("fpr_pooled", "Pooled", BLUE), ("fpr_clean", "Clean-only", AMBER), ("fpr_percond", "Per-condition", EMERALD)], f"{wm_name.capitalize()} — Measured Test FPR (target ≤ 0.01)"),
    ):
        for k, (col, lbl, colr) in enumerate(metrics):
            ax.barh(y + (k - 1) * h, sub[col].to_numpy(), height=h, color=colr, label=lbl, alpha=0.9)
        ax.set_title(title, pad=10, color=INK)
        ax.grid(True, axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    ax2.axvline(0.01, color=CRIMSON, linestyle="--", linewidth=1.1, label="Target FPR = 0.01")
    ax1.set_xlim(0, 1.05)
    ax2.set_xlim(0, max(0.06, float(sub[["fpr_pooled", "fpr_clean", "fpr_percond"]].to_numpy().max()) * 1.12))
    ax1.set_yticks(y)
    ax1.set_yticklabels([nice_label(c) for c in sub["condition"]], fontsize=8.8)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.2)
    fig.suptitle("Threshold Calibration Sensitivity: Pooled vs. Clean-Only vs. Per-Condition", fontsize=12.4, fontweight="bold", color=INK, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_v2(summary_csv: Path, wm_name: str, out_path: Path) -> None:
    if not summary_csv.exists():
        return
    df = pd.read_csv(summary_csv)
    sub = df[(df["split"] == "test-clean") & (df["watermark"] == wm_name)].copy()
    if len(sub) == 0:
        return
    sub["family"] = sub["condition"].map(classify_family)
    sub["x_kbps"] = sub["actual_kbps"].clip(lower=0.5)
    markers = {"reference": "s", "traditional": "o", "neural": "^", "enhancer": "D"}

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.axhspan(-0.08, 0.18, color="#FEE2E2", alpha=0.45, zorder=0)
    ax.text(0.50, 0.125, "Laundering Zone", color="#991B1B", fontsize=8.5, style="italic")
    ax.axhspan(0.82, 1.15, color="#DCFCE7", alpha=0.40, zorder=0)
    ax.text(0.50, 1.07, "Provenance Preserved", color="#166534", fontsize=8.5, style="italic")

    pesq_vals = pd.to_numeric(sub["pesq_mean"], errors="coerce")
    norm = plt.Normalize(vmin=max(1.0, np.nanmin(pesq_vals) - 0.1), vmax=min(4.6, np.nanmax(pesq_vals) + 0.1))
    cmap = plt.cm.viridis

    for fam, grp in sub.groupby("family"):
        p_g = pd.to_numeric(grp["pesq_mean"], errors="coerce").fillna(2.0)
        ax.scatter(
            grp["x_kbps"], grp["tpr_pooled"],
            c=p_g, cmap=cmap, norm=norm,
            s=125, marker=markers.get(fam, "o"),
            edgecolors=INK, linewidths=0.9, zorder=4,
        )
        yerr = np.vstack([
            (grp["tpr_pooled"] - grp["tpr_pooled_ci_low"]).clip(0),
            (grp["tpr_pooled_ci_high"] - grp["tpr_pooled"]).clip(0),
        ])
        ax.errorbar(grp["x_kbps"], grp["tpr_pooled"], yerr=yerr, fmt="none", ecolor=SLATE, elinewidth=0.9, capsize=2.5, zorder=3)

    # Explicit non-overlapping label offsets (dx, dy in pts)
    offsets = {
        "ref_wav": (-22, -18),
        "mp3_48k": (4, 14),
        "aac_32k": (0, -17),
        "mp3_24k": (-12, 22),
        "opus_24k": (-16, -24),
        "aac_16k": (-10, 12),
        "opus_12k": (-32, -18),
        "encodec_12.0k": (-44, 12),
        "mp3_12k": (8, 4),
        "opus_6k": (8, 4),
        "encodec_6.0k": (8, 6),
        "encodec_3.0k": (8, -4),
        "encodec_1.5k": (8, 4),
        "mimi_1.1k": (6, 22),
        "snac_0.98k": (-8, 12),
        "wavtok_0.9k": (-36, -15),
    }
    for _, r in sub.iterrows():
        cid = str(r["condition"])
        wer_s = f"{float(r['wer_noloop'])*100:.1f}%" if pd.notna(r["wer_noloop"]) and str(r["wer_noloop"]) != "" else ""
        lbl = f"{nice_label(cid)}" + (f" ({wer_s})" if wer_s else "")
        dx, dy = offsets.get(cid, (6, 5))
        ha = "right" if dx < -20 else "left"
        ax.annotate(lbl, (r["x_kbps"], r["tpr_pooled"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.6, color=INK, ha=ha,
                    arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6) if abs(dx) > 14 or abs(dy) > 14 else None,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82), zorder=5)

    ax.set_xscale("log")
    ax.set_xlim(0.45, 420)
    ax.set_ylim(-0.08, 1.15)
    ax.set_xticks([0.5, 1, 1.5, 3, 6, 12, 24, 48, 256])
    ax.set_xticklabels(["0.5", "1", "1.5", "3", "6", "12", "24", "48", "256"])
    ax.set_xlabel("Actual Delivered Bitrate (kbps, log scale; ffprobe-verified for traditional codecs)")
    ax.set_ylabel("TPR @ 1% FPR (pooled dev-clean threshold)")
    ax.set_title(f"Rate–Utility–Provenance Frontier ({wm_name.capitalize()}, test-clean)", pad=10, color=INK)
    ax.grid(True, which="both", color=GRID, linewidth=0.7, zorder=1)
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
    cbar.set_label("Wideband PESQ (16 kHz)")

    handles = [
        plt.Line2D([0], [0], marker=markers[f], color="w", label=f.capitalize(), markerfacecolor="#64748B", markeredgecolor=INK, markersize=8.5)
        for f in ("reference", "traditional", "neural", "enhancer")
        if f in set(sub["family"])
    ]
    ax.legend(handles=handles, title="Codec Family", loc="lower right", frameon=True, fontsize=8.3)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results/v2")
    p.add_argument("--out-dir", default="figures/v2")
    args = p.parse_args()
    rdir = Path(args.results_dir)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    plot_causal_ablations(rdir / "local_ablations.csv", odir / "fig_v2_causal_ablations.png")
    plot_cross_watermark_heatmap(rdir / "summary_v2.csv", odir / "fig_v2_cross_watermark_heatmap.png")
    plot_threshold_sensitivity(rdir / "summary_v2.csv", "audioseal", odir / "fig_v2_threshold_sensitivity.png")
    plot_pareto_v2(rdir / "summary_v2.csv", "audioseal", odir / "fig_v2_pareto.png")
    print(f"Generated v2 figures in {odir}")


if __name__ == "__main__":
    main()

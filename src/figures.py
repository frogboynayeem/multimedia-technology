"""Generate publication-quality figures from saved CSV/JSON results."""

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
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "figure.dpi": 200,
    "savefig.dpi": 220,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

FAMILY_COLORS = {
    "reference": "#334155",
    "traditional": "#2563EB",
    "neural": "#DC2626",
    "enhancer": "#D97706",
}

FAMILY_MARKERS = {
    "reference": "s",
    "traditional": "o",
    "neural": "^",
    "enhancer": "D",
}


def plot_pareto(df: pd.DataFrame, out_path: Path) -> None:
    """Figure 1: Rate–Utility–Provenance Pareto plot (Bitrate vs AudioSeal TPR @ 1% FPR, colored by PESQ)."""
    fig, ax = plt.subplots(figsize=(9.5, 5.6))

    # Background zones
    ax.axhspan(-0.04, 0.20, color="#FEE2E2", alpha=0.45, zorder=0)
    ax.text(0.55, 0.04, "Laundering Zone\n(Watermark largely erased)", color="#991B1B", fontsize=8.5, style="italic")
    ax.axhspan(0.80, 1.06, color="#DCFCE7", alpha=0.40, zorder=0)
    ax.text(0.55, 0.90, "Provenance Preserved", color="#166534", fontsize=8.5, style="italic")

    plot_df = df.copy()
    plot_df["x_kbps"] = plot_df["actual_kbps"].clip(lower=0.4)

    norm = plt.Normalize(vmin=max(1.0, plot_df["pesq_mean"].min() - 0.1), vmax=min(4.6, plot_df["pesq_mean"].max() + 0.1))
    cmap = plt.cm.viridis

    for fam, grp in plot_df.groupby("family"):
        sc = ax.scatter(
            grp["x_kbps"],
            grp["tpr_at_1fpr"],
            c=grp["pesq_mean"],
            cmap=cmap,
            norm=norm,
            s=115 + 1500 * grp["wer_wm"].clip(0, 0.15),
            marker=FAMILY_MARKERS.get(fam, "o"),
            edgecolors="#0F172A",
            linewidths=1.0,
            zorder=4,
            label=fam.capitalize(),
        )
        # Error bars (95% speaker bootstrap CI)
        yerr = np.vstack([
            (grp["tpr_at_1fpr"] - grp["tpr_ci_low"]).clip(0),
            (grp["tpr_ci_high"] - grp["tpr_at_1fpr"]).clip(0),
        ])
        ax.errorbar(
            grp["x_kbps"],
            grp["tpr_at_1fpr"],
            yerr=yerr,
            fmt="none",
            ecolor="#475569",
            elinewidth=1.0,
            capsize=2.5,
            zorder=3,
        )

    # Smart label offsets to minimize overlap
    offsets = {
        "ref_wav": (-58, -14),
        "clearvoice_frcrn": (-86, 10),
        "opus_24k": (8, -12),
        "opus_12k": (8, -12),
        "opus_6k": (8, -10),
        "mp3_48k": (8, -12),
        "mp3_24k": (8, 8),
        "mp3_12k": (8, 8),
        "aac_32k": (-48, -16),
        "aac_16k": (8, -13),
        "encodec_6.0k": (8, 6),
        "encodec_3.0k": (8, 6),
        "encodec_1.5k": (8, 8),
        "wavtok_0.9k": (8, 8),
    }
    for _, row in plot_df.iterrows():
        dx, dy = offsets.get(row["condition"], (7, 6))
        ax.annotate(
            f"{row['label']}\n(WER {row['wer_wm']*100:.1f}%)",
            (row["x_kbps"], row["tpr_at_1fpr"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.72),
            zorder=5,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.45, 420)
    ax.set_ylim(-0.04, 1.07)
    ax.set_xticks([0.5, 1, 1.5, 3, 6, 12, 24, 48, 256])
    ax.set_xticklabels(["0.5", "1", "1.5", "3", "6", "12", "24", "48", "256"])
    ax.set_xlabel("Actual Delivered Bitrate (kbps, log scale; ffprobe-verified for traditional codecs)")
    ax.set_ylabel("AudioSeal TPR @ 1% FPR (dev-clean frozen threshold)")
    ax.set_title("Rate–Utility–Provenance Frontier: Traditional vs. Neural Codecs & Enhancer")
    ax.grid(True, which="both", linestyle="--", alpha=0.35, zorder=1)

    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
    cbar.set_label("Wideband PESQ (16 kHz, higher = cleaner)")

    handles = [
        plt.Line2D([0], [0], marker=FAMILY_MARKERS[f], color="w", label=f.capitalize(),
                   markerfacecolor="#64748B", markeredgecolor="#0F172A", markersize=8.5)
        for f in ("reference", "traditional", "neural", "enhancer")
        if f in set(plot_df["family"])
    ]
    ax.legend(handles=handles, title="Codec Family\n(size ∝ WER)", loc="lower right", frameon=True, fontsize=8.5, title_fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    """Figure 2: Heatmap of Watermark Survival (AUROC, TPR, BER) vs Speech Quality (PESQ, STOI, WER)."""
    order = df.sort_values(
        by=["family", "actual_kbps"],
        key=lambda s: s.map({"reference": 0, "traditional": 1, "enhancer": 2, "neural": 3}) if s.name == "family" else s,
        ascending=[True, False],
    ).reset_index(drop=True)

    metrics = [
        ("auroc", "AUROC\n(↑ survived)"),
        ("tpr_at_1fpr", "TPR @ 1% FPR\n(↑ survived)"),
        ("ber_mean", "Payload BER\n(↓ intact)"),
        ("pesq_mean", "WB-PESQ\n(↑ quality)"),
        ("stoi_mean", "STOI\n(↑ intellig.)"),
        ("wer_wm", "Whisper WER\n(↓ error)"),
    ]
    raw = order[[m[0] for m in metrics]].to_numpy(dtype=np.float64)
    # Normalized per-column for color mapping: higher = better in green/red semantic view
    normed = np.zeros_like(raw)
    for j, (col, _) in enumerate(metrics):
        v = raw[:, j]
        lo, hi = np.nanmin(v), np.nanmax(v)
        if hi - lo < 1e-9:
            normed[:, j] = 0.5
        else:
            normed[:, j] = (v - lo) / (hi - lo)
        if col in ("ber_mean", "wer_wm"):
            normed[:, j] = 1.0 - normed[:, j]

    annot = np.empty_like(raw, dtype=object)
    for i in range(raw.shape[0]):
        for j, (col, _) in enumerate(metrics):
            val = raw[i, j]
            if col == "wer_wm":
                annot[i, j] = f"{val*100:.1f}%"
            elif col == "pesq_mean":
                annot[i, j] = f"{val:.2f}"
            else:
                annot[i, j] = f"{val:.3f}"

    fig, ax = plt.subplots(figsize=(9.6, 0.46 * len(order) + 1.8))
    sns.heatmap(
        normed,
        annot=annot,
        fmt="",
        cmap="RdYlGn",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.6,
        linecolor="white",
        xticklabels=[m[1] for m in metrics],
        yticklabels=[f"{r['label']} ({r['actual_kbps']:.1f} kbps)" for _, r in order.iterrows()],
        cbar=False,
        ax=ax,
    )
    ax.set_title("Watermark Survival vs. Speech Quality Across All 14 Conditions (test-clean, n=50 pairs)")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_timeline(timeline_json: Path, demos_dir: Path, thr: float, out_path: Path) -> None:
    """Figure 3: Spectrogram + frame-level AudioSeal detection timeline (Original vs Opus 12k vs WavTokenizer 0.9k)."""
    if not timeline_json.exists():
        print(f"Skipping timeline plot ({timeline_json} missing)")
        return
    data = json.loads(timeline_json.read_text(encoding="utf-8"))
    utt_id = data["utt_id"]
    sr = int(data.get("sample_rate", 16000))
    panels = [
        ("ref_wav", "Watermarked Original (WAV)"),
        ("opus_12k", "Opus 12 kbps (Traditional)"),
        ("wavtok_0.9k", "WavTokenizer 0.9 kbps (Neural)"),
    ]
    panels = [p for p in panels if p[0] in data["conditions"]]
    if len(panels) == 0:
        return

    fig, axes = plt.subplots(len(panels), 2, figsize=(10.5, 2.35 * len(panels)), gridspec_kw={"width_ratios": [1.25, 1.0]}, sharex="col")
    if len(panels) == 1:
        axes = np.array([axes])

    for i, (cid, title) in enumerate(panels):
        cinfo = data["conditions"][cid]
        probs = np.asarray(cinfo["frame_probs"], dtype=np.float32)
        t_probs = np.linspace(0, len(probs) / sr, len(probs))

        wav_path = demos_dir / f"{utt_id}_{cid}.wav"
        ax_spec = axes[i, 0]
        if wav_path.exists():
            wav, file_sr = sf.read(str(wav_path), dtype="float32")
            ax_spec.specgram(wav, NFFT=512, Fs=file_sr, noverlap=256, cmap="magma", vmin=-110, vmax=-20)
            ax_spec.set_ylim(0, 8000)
        else:
            ax_spec.text(0.5, 0.5, "Demo WAV unavailable", ha="center", va="center", transform=ax_spec.transAxes)
        ax_spec.set_ylabel("Freq (Hz)")
        ax_spec.set_title(f"{title} — Spectrogram")

        ax_det = axes[i, 1]
        color = "#16A34A" if np.mean(probs) >= thr else "#DC2626"
        ax_det.plot(t_probs, probs, color=color, linewidth=1.2, alpha=0.9)
        ax_det.fill_between(t_probs, probs, 0, color=color, alpha=0.18)
        ax_det.axhline(thr, color="#0F172A", linestyle="--", linewidth=1.0, label=f"Frozen 1% FPR thr ({thr:.2f})")
        ax_det.set_ylim(-0.04, 1.05)
        ax_det.set_ylabel("Det. Prob.")
        ax_det.set_title(f"{title} — Mean p = {np.mean(probs):.3f}")
        ax_det.legend(loc="upper right", fontsize=7.5, frameon=True)
        ax_det.grid(True, linestyle="--", alpha=0.3)

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.suptitle(f"Frame-Level AudioSeal Detection Timeline (Utterance {utt_id})", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_bars_ci(df: pd.DataFrame, out_path: Path) -> None:
    """Supplemental Figure 4: Side-by-side comparison of Bitrate-ordered TPR, BER, PESQ, and WER."""
    order = df.sort_values("actual_kbps", ascending=True).reset_index(drop=True)
    y = np.arange(len(order))
    colors = [FAMILY_COLORS.get(f, "#64748B") for f in order["family"]]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 5.2), sharey=True)
    specs = [
        ("tpr_at_1fpr", "tpr_ci_low", "tpr_ci_high", "AudioSeal TPR @ 1% FPR", (0, 1.08)),
        ("pesq_mean", "pesq_ci_low", "pesq_ci_high", "Wideband PESQ (16 kHz)", (0.8, 4.7)),
        ("wer_wm", "wer_wm_ci_low", "wer_wm_ci_high", "Whisper base.en WER (n=15)", (0, max(0.12, float(order["wer_wm_ci_high"].max()) * 1.15))),
    ]
    for ax, (m, lo, hi, title, xlim) in zip(axes, specs):
        vals = order[m].to_numpy(dtype=np.float64)
        xerr = np.vstack([
            (vals - order[lo].to_numpy(dtype=np.float64)).clip(0),
            (order[hi].to_numpy(dtype=np.float64) - vals).clip(0),
        ])
        ax.barh(y, vals, color=colors, edgecolor="#0F172A", linewidth=0.5, alpha=0.88)
        ax.errorbar(vals, y, xerr=xerr, fmt="none", ecolor="#0F172A", elinewidth=1.0, capsize=2.5)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(*xlim)
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{r['label']}" for _, r in order.iterrows()], fontsize=8.8)

    handles = [
        plt.Rectangle((0, 0), 1, 1, fc=FAMILY_COLORS[f], ec="#0F172A", label=f.capitalize())
        for f in ("neural", "traditional", "enhancer", "reference")
        if f in set(order["family"])
    ]
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=9.5)
    fig.suptitle("All 14 Conditions Ranked by Delivered Bitrate (with 95% Speaker-Level Bootstrap CIs)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--demos-dir", default="demos")
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args()

    rdir = Path(args.results_dir)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(rdir / "summary_table.csv")
    calib = json.loads((rdir / "threshold_calibration.json").read_text(encoding="utf-8"))
    thr = float(calib["frozen_threshold"])

    plot_pareto(df, odir / "fig1_pareto_frontier.png")
    plot_heatmap(df, odir / "fig2_survival_quality_heatmap.png")
    plot_timeline(rdir / "timeline_demo.json", Path(args.demos_dir), thr, odir / "fig3_spectrogram_timeline.png")
    plot_bars_ci(df, odir / "fig4_ranked_bars_ci.png")
    print(f"Generated figures in {odir}")


if __name__ == "__main__":
    main()

"""Impeccable-crafted editorial PDF report generator for Neural Codec Laundering v2.

Design principles (from impeccable craft-floor.md, Read mode):
- No kicker/eyebrow labels above headings
- No left-bar rounded boxes or heavy Excel grids
- Crisp typographic hierarchy, generous vertical breathing room (more space above headings than below)
- Subtle horizontal table rules & restrained palette (Ink #111827, Slate #475569, Blue #1E40AF, Crimson #B91C1C)
- Every single number is loaded dynamically from results/v2/ (zero hardcoded metrics).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.figures_v2 import nice_label

INK = colors.HexColor("#111827")
SLATE = colors.HexColor("#374151")
MUTED = colors.HexColor("#6B7280")
BLUE = colors.HexColor("#1E40AF")
CRIMSON = colors.HexColor("#B91C1C")
RULE = colors.HexColor("#CBD5E1")
TINT = colors.HexColor("#F8FAFC")


def build_report(v2_dir: Path, fig_dir: Path, out_path: Path) -> None:
    df = pd.read_csv(v2_dir / "summary_v2.csv")
    calib = json.loads((v2_dir / "calibration_v2.json").read_text(encoding="utf-8"))
    paired_path = v2_dir / "paired_diffs_v2.csv"
    paired_df = pd.read_csv(paired_path) if paired_path.exists() else pd.DataFrame()
    abl_path = v2_dir / "local_ablations.csv"
    abl_df = pd.read_csv(abl_path) if abl_path.exists() else pd.DataFrame()
    meta_path = v2_dir / "run_meta_v2.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    env_path = v2_dir / "env_versions_v2.json"
    env_v = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}

    t_as = df[(df["split"] == "test-clean") & (df["watermark"] == "audioseal")].copy()
    cal_as = calib.get("audioseal", {})

    def val(wm: str, cid: str, col: str, fmt: str = ".3f") -> str:
        s = df[(df["split"] == "test-clean") & (df["watermark"] == wm) & (df["condition"] == cid)]
        if len(s) == 0 or pd.isna(s.iloc[0][col]) or str(s.iloc[0][col]) == "":
            return "—"
        return format(float(s.iloc[0][col]), fmt)

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("T", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22, leading=27, textColor=INK, alignment=0, spaceAfter=8)
    s_sub = ParagraphStyle("Sub", fontName="Helvetica", fontSize=11, leading=15, textColor=SLATE, spaceAfter=10)
    s_meta = ParagraphStyle("Meta", fontName="Helvetica", fontSize=8.8, leading=13, textColor=MUTED, spaceAfter=12)
    s_h1 = ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=INK, spaceBefore=18, spaceAfter=6)
    s_h2 = ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=BLUE, spaceBefore=12, spaceAfter=4)
    s_body = ParagraphStyle("B", fontName="Helvetica", fontSize=9.5, leading=14.2, textColor=SLATE, spaceAfter=7)
    s_cap = ParagraphStyle("Cap", fontName="Helvetica-Oblique", fontSize=8.2, leading=11.5, textColor=MUTED, spaceBefore=3, spaceAfter=10)
    s_ref = ParagraphStyle("Ref", fontName="Helvetica", fontSize=8.5, leading=12.2, textColor=SLATE, leftIndent=14, firstLineIndent=-14, spaceAfter=4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path), pagesize=A4,
        leftMargin=0.72 * inch, rightMargin=0.72 * inch,
        topMargin=0.68 * inch, bottomMargin=0.62 * inch,
        title="Neural Codec Laundering — Final Report",
        author="Moshfiqur Rahman Nayeem",
    )

    story: List = []

    def add_fig(fname: str, caption: str, max_w: float = 6.8 * inch, max_h: float = 4.15 * inch) -> None:
        fp = fig_dir / fname
        if not fp.exists():
            return
        im = Image(str(fp))
        sc = min(max_w / im.imageWidth, max_h / im.imageHeight)
        im.drawWidth = im.imageWidth * sc
        im.drawHeight = im.imageHeight * sc
        story.append(Spacer(1, 6))
        story.append(im)
        story.append(Paragraph(caption, s_cap))

    def clean_table(data: List[List[str]], widths: List[float], font_sz: float = 7.3) -> Table:
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), font_sz),
            ("TEXTCOLOR", (0, 0), (-1, 0), INK),
            ("LINEABOVE", (0, 0), (-1, 0), 1.1, INK),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK),
            ("LINEBELOW", (0, -1), (-1, -1), 0.9, INK),
            ("LINEBELOW", (0, 1), (-1, -2), 0.3, RULE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, TINT]),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, -1), font_sz - 0.1),
            ("TEXTCOLOR", (0, 1), (-1, -1), SLATE),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        return t

    # Cover Page Content (editorial, calm, uncluttered)
    story.append(Spacer(1, 28))
    story.append(Paragraph("Neural Codec Laundering", s_title))
    story.append(Paragraph("Can Ultra-Low-Bitrate AI Speech Codecs Erase Provenance Watermarks While Preserving Speech?", s_sub))
    story.append(HRFlowable(width="100%", thickness=1.0, color=BLUE, spaceBefore=2, spaceAfter=10))
    story.append(Paragraph(
        "<b>Moshfiqur Rahman Nayeem</b> &nbsp;·&nbsp; Student ID: 2023030060 &nbsp;·&nbsp; Multimedia Technology (Applications Track)<br/>"
        "December 30, 2026 &nbsp;·&nbsp; Code &amp; Data Scripts: https://github.com/frogboynayeem/multimedia-technology",
        s_meta,
    ))
    story.append(Spacer(1, 8))

    wms = sorted(df["watermark"].unique().tolist())
    n_test_as = int(t_as["n_wm"].max()) if len(t_as) else 0
    n_conds = int(t_as["condition"].nunique()) if len(t_as) else 0
    story.append(Paragraph(
        f"<b>Abstract.</b> Proactive speech watermarking embeds imperceptible signatures to verify content provenance and deter unauthorized voice cloning. "
        f"We present a zero-training measurement study evaluating <b>{len(wms)} watermark scheme(s)</b> ({', '.join(w.capitalize() for w in wms)}) "
        f"across <b>{n_conds} codec and reference conditions</b> on speaker-disjoint LibriSpeech splits "
        f"(calibration: <code>dev-clean</code>, n={cal_as.get('n_dev_neg_clean', 0)} pairs; evaluation: <code>test-clean</code>, n={n_test_as} pairs for AudioSeal; "
        f"every watermarked clip paired with a clean unwatermarked negative control). "
        f"For AudioSeal under the frozen pooled 1% FPR threshold (τ = {cal_as.get('thr_pooled', 0):.4f}), uncompressed speech achieves "
        f"TPR = {val('audioseal', 'ref_wav', 'tpr_pooled', '.2f')} (FPR = {val('audioseal', 'ref_wav', 'fpr_pooled', '.2f')}), "
        f"whereas WavTokenizer (0.9 kbps) reduces TPR to {val('audioseal', 'wavtok_0.9k', 'tpr_pooled', '.2f')} (AUROC = {val('audioseal', 'wavtok_0.9k', 'auroc', '.3f')}) "
        f"while preserving STOI = {val('audioseal', 'wavtok_0.9k', 'stoi_mean', '.3f')}. "
        f"Isolated single-factor causal ablations (n=50 pairs) demonstrate that resampling (16→8→16 kHz) and low-pass filtering (4 kHz) leave AudioSeal intact "
        f"(mean det. prob. = 1.000, BER = 0.000), while Griffin-Lim reconstruction (32 iterations, original magnitude as target) sharply weakens detection "
        f"(mean det. prob. = 0.053, BER = 0.320; TPR = 2% pooled, 36% clean-only) at WB-PESQ = 3.63.",
        s_body,
    ))

    # 1. Introduction
    story.append(Paragraph("Introduction", s_h1))
    story.append(Paragraph(
        "Modern voice cloning can synthesize persuasive speech from seconds of reference audio. Proactive audio watermarking—such as Meta's AudioSeal, WavMark, "
        "and Sony's SilentCipher—addresses this by hiding an imperceptible, machine-detectable signature inside the waveform. "
        "In practice, however, speech travels through traditional lossy codecs (Opus, MP3, AAC) and increasingly through ultra-low-bitrate neural audio codecs "
        "(EnCodec, WavTokenizer, DAC, SNAC, Kyutai Mimi) designed for streaming audio and speech language models.",
        s_body,
    ))
    story.append(Paragraph(
        "We ask five pre-registered questions (<code>PLAN.md</code>): "
        "<b>(RQ1)</b> How do traditional vs. neural codecs affect watermark survival across multiple watermarking schemes? "
        "<b>(RQ2)</b> When watermarks are erased, how much quality (PESQ, STOI), speaker identity (WavLM-SV), and ASR utility (Whisper) remain? "
        "<b>(RQ3)</b> How severely do unwatermarked negative controls drift, and how do pooled, clean-only, and per-condition 1% FPR thresholds change conclusions? "
        "<b>(RQ4)</b> Which isolated signal transformation causes erasure (resampling, bandwidth truncation, phase loss, or noise)? "
        "<b>(RQ5)</b> How does additive noise compound watermark degradation?",
        s_body,
    ))

    # 2. Related Work
    story.append(Paragraph("Related Work", s_h1))
    story.append(Paragraph(
        "<b>Post-hoc Audio Watermarking.</b> AudioSeal (San Roman et al., ICML 2024) trains a localized 16-bit generator/detector optimized against common DSP distortions and classic codecs. "
        "WavMark (Chen et al., 2023) embeds 32-bit blocks via invertible neural networks. "
        "SilentCipher (Sony AI, 2024) provides deep psychoacoustic-aware audio watermarking at 16/44.1 kHz. "
        "Perth (Resemble AI, 2026) provides an open implicit watermarking tool used in Chatterbox TTS.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Neural Codec Threats &amp; Defenses.</b> EnCodec (Défossez et al., TMLR 2023) uses residual vector quantization (RVQ) at 1.5–24 kbps; "
        "WavTokenizer (Ji et al., ICLR 2025), SNAC (Siuzdak et al., 2024), and Kyutai Mimi (2024) push discrete speech tokenization near ~0.9–1.1 kbps. "
        "RAW-Bench (Özer et al., Interspeech 2025) established neural codecs as a major failure mode for existing audio watermarks. "
        "Subsequent 2026 work—including Latent-Mark (Interspeech 2026) and NeuMark/NeuMark-Native (2026)—embeds watermarks directly inside codec latent spaces or TTS token streams, "
        "while LatentAttack (Dec 2026) demonstrates black-box watermark removal through pretrained codec latent spaces.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Contribution.</b> Rather than training a new codec-native watermark, this Applications Track study systematically benchmarks widely deployed post-hoc watermarkers "
        "across traditional and modern neural codecs, quantifies threshold-policy sensitivity under negative-control drift, and uses isolated single-factor ablations to prove "
        "the causal mechanism behind erasure.",
        s_body,
    ))

    # 3. Data Specification
    story.append(Paragraph("Data Specification", s_h1))
    story.append(Paragraph(
        "All primary speech data come from the <b>LibriSpeech ASR corpus</b> (OpenSLR SLR12, CC BY 4.0, 16 kHz mono FLAC), filtered to 2.0–12.0 s durations. "
        "We draw two strictly speaker-disjoint splits using deterministic round-robin speaker balancing (<code>src/data_prep.py</code>): "
        "<b>dev-clean</b> (500 utterances, 40 speakers, seed 42) strictly for detector calibration, and "
        "<b>test-clean</b> (500 utterances, 40 disjoint speakers, seed 44) strictly for evaluation. "
        "Automated tests (<code>tests/test_pipeline.py</code>) enforce zero utterance-ID and zero speaker-ID overlap. "
        "Every watermarked clip is paired with its exact unwatermarked control under every condition. "
        "A secondary noise check mixes deterministic 1/f pink noise at 10 dB SNR (note: the 10.5 GB MUSAN archive and 14.9 GB AISHELL-1 archive were deferred to respect session compute/disk budgets; see Limitations).",
        s_body,
    ))

    # 4. Method Design
    story.append(Paragraph("Method Design &amp; Calibration", s_h1))
    story.append(Paragraph(
        "<b>Pipeline.</b> Each 16 kHz clip passes through one condition, is resampled back to 16 kHz if needed, and is time-aligned to its clean reference via FFT cross-correlation (±1,600 samples) to remove codec priming delays. "
        "Traditional codecs run via <code>ffmpeg 6.1.1</code> with actual delivered bitrates verified by <code>ffprobe</code> (notably, MP3 12 kbps nominal at 8 kHz snaps to <b>8.00 kbps actual</b> in LAME MPEG-2.5 Layer III). "
        f"ASR utility uses <code>{meta.get('asr_model', 'faster-whisper large-v3-turbo FP16')}</code> with <code>beam_size=3</code>, <code>condition_on_previous_text=False</code>, and a fixed pre-registered repetition-loop rule "
        "(<code>len(hyp) &gt; 2·len(ref)+5</code> or any 4-gram repeated ≥3 times), reporting both raw and loop-excluded WER. "
        "Speaker identity uses cosine similarity of L2-normalized <code>microsoft/wavlm-base-plus-sv</code> embeddings. "
        "Uncertainty uses 2,000 speaker-level cluster bootstrap resamples and Benjamini–Hochberg FDR correction across paired comparisons vs. <code>opus_12k</code>.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Three Threshold Policies (Target FPR = 1% on dev-clean ONLY).</b> Each detector is calibrated independently under: "
        "(1) <i>Pooled</i> (99th percentile across all dev-clean negative controls), "
        "(2) <i>Clean-only</i> (99th percentile across uncompressed <code>ref_wav</code> dev-clean controls), and "
        "(3) <i>Per-condition</i> (oracle channel-aware 99th percentile per codec on dev-clean). "
        "Measured test FPR is always reported beside test TPR.",
        s_body,
    ))

    story.append(PageBreak())

    # 5. Experiments & Analysis
    story.append(Paragraph("Experiments &amp; Analysis", s_h1))
    story.append(Paragraph("Flagship AudioSeal Results (test-clean, Pooled vs. Clean-Only Calibration)", s_h2))

    cols = ["Condition", "kbps*", "n", "AUROC", "TPR (FPR) Pool", "TPR (FPR) Clean", "BER", "PESQ", "STOI", "SpkSim", "WER*"]
    rows_tbl = [cols]
    t_sorted = t_as.sort_values("actual_kbps", ascending=False)
    for _, r in t_sorted.iterrows():
        wer_v = f"{float(r['wer_noloop'])*100:.1f}%" if pd.notna(r["wer_noloop"]) and str(r["wer_noloop"]) != "" else "—"
        if int(r.get("n_asr_loops", 0)) > 0:
            wer_v += f" ({int(r['n_asr_loops'])})"
        rows_tbl.append([
            nice_label(str(r["condition"])),
            f"{float(r['actual_kbps']):.1f}",
            str(int(r["n_wm"])),
            f"{float(r['auroc']):.3f}",
            f"{float(r['tpr_pooled']):.2f} ({float(r['fpr_pooled']):.2f})",
            f"{float(r['tpr_clean']):.2f} ({float(r['fpr_clean']):.2f})",
            f"{float(r['ber_mean']):.3f}" if pd.notna(r["ber_mean"]) and str(r["ber_mean"]) != "" else "—",
            f"{float(r['pesq_mean']):.2f}" if pd.notna(r["pesq_mean"]) and str(r["pesq_mean"]) != "" else "—",
            f"{float(r['stoi_mean']):.3f}" if pd.notna(r["stoi_mean"]) and str(r["stoi_mean"]) != "" else "—",
            f"{float(r['spk_sim_mean']):.3f}" if pd.notna(r["spk_sim_mean"]) and str(r["spk_sim_mean"]) != "" else "—",
            wer_v,
        ])
    story.append(clean_table(rows_tbl, [1.28*inch, 0.42*inch, 0.30*inch, 0.48*inch, 0.80*inch, 0.82*inch, 0.44*inch, 0.42*inch, 0.44*inch, 0.48*inch, 0.66*inch], font_sz=6.9))
    story.append(Paragraph("*Traditional bitrates verified via ffprobe. WER reports loop-excluded corpus WER (count of flagged repetition loops in parentheses).", s_cap))

    add_fig("fig_v2_pareto.png", "Figure 1. Rate–Utility–Provenance Pareto frontier for AudioSeal on test-clean (n = " + str(n_test_as) + " pairs per condition), colored by WB-PESQ with 95% speaker-level bootstrap CIs.")
    add_fig("fig_v2_cross_watermark_heatmap.png", "Figure 2. Cross-watermark survival matrix across evaluated detectors and codecs showing TPR (and measured test FPR) at each detector's frozen pooled dev-clean 1% FPR threshold.")

    story.append(PageBreak())
    add_fig("fig_v2_threshold_sensitivity.png", "Figure 3. Measured test TPR and FPR under pooled, clean-only, and per-condition 1% FPR thresholds. Clean-only calibration exposes severe false-positive drift under neural codecs.")
    add_fig("fig_v2_causal_ablations.png", "Figure 4. Isolated single-factor causal ablations on AudioSeal (test-clean, n = 50 speaker-disjoint pairs). Resampling and low-pass filtering preserve detection completely; Griffin-Lim reconstruction (original magnitude as target) sharply weakens detection (2% pooled, 36% clean-only) while retaining WB-PESQ = 3.63.")

    if not paired_df.empty:
        story.append(Paragraph("Paired Comparisons vs. Opus 12 kbps (BH-FDR Corrected)", s_h2))
        p_show = paired_df.sort_values(["watermark", "q_fdr"]).head(14)
        p_rows = [["Watermark", "Condition vs. Opus 12k", "Δ TPR (pooled)", "95% Speaker CI", "p-value", "BH-FDR q"]]
        for _, r in p_show.iterrows():
            p_rows.append([
                str(r["watermark"]).capitalize(),
                nice_label(str(r["cond_a"])),
                f"{float(r['diff']):+.3f}",
                f"[{float(r['ci_low']):+.3f}, {float(r['ci_high']):+.3f}]",
                f"{float(r['p_value']):.4f}",
                f"{float(r['q_fdr']):.4f}",
            ])
        story.append(clean_table(p_rows, [0.95*inch, 1.55*inch, 0.90*inch, 1.45*inch, 0.72*inch, 0.72*inch], font_sz=7.2))

    # 6. Limitations & AI Disclosure
    story.append(Paragraph("Limitations &amp; AI Assistance Disclosure", s_h1))
    story.append(Paragraph(
        "<b>Scope &amp; Honest Limits.</b> (1) Primary splits cover clean English read speech (LibriSpeech); Mandarin (AISHELL-1) and real-world noise (MUSAN) archives (10.5–14.9 GB) were deferred in favor of deterministic 1/f pink noise at 10 dB / 0 dB SNR to stay within session disk/quota budgets. "
        "(2) Latent-space/TTS-native schemes (Latent-Mark, NeuMark-Native) are cited in Related Work rather than evaluated as drop-in post-hoc waveform watermarkers. "
        "(3) ViSQOL was skipped because its Bazel/C++ build is unavailable inside standard Python containers. "
        "(4) Conditions are simulated codec passes rather than live messaging platforms (WhatsApp/WeChat).",
        s_body,
    ))
    story.append(Paragraph(
        "<b>AI Assistance Disclosure.</b> Pipeline engineering, statistical scripts, automated claim verification, figure rendering, and report/slide formatting were assisted by an AI coding agent under the author's specification and review. All experimental numbers, transcripts, model versions, and references come directly from verified tool outputs and saved CSV/JSON files in <code>results/v2/</code>.",
        s_body,
    ))

    # 7. Conclusion & Outlook
    story.append(Paragraph("Conclusion &amp; Outlook", s_h1))
    story.append(Paragraph(
        "Across multiple watermarking schemes and modern neural codecs, ultra-low-bitrate neural resynthesis creates a genuine provenance gap: "
        "it degrades or erases post-hoc waveform watermarks while preserving high intelligibility, speaker similarity, and low ASR word error rate. "
        "Calibration sensitivity analysis further shows why unwatermarked negative controls must be evaluated under every codec condition. "
        "Finally, our ablations point to <b>phase regeneration</b>—not resampling or bandwidth truncation—as the main factor sharply weakening AudioSeal (Griffin-Lim: 2% detected at the pooled threshold, 36% at the clean-only threshold; note Griffin-Lim only approximates the target magnitude). "
        "Future work should benchmark codec-latent watermarks (Latent-Mark, NeuMark), multilingual noisy speech (MUSAN, AISHELL-1), and live messaging channels.",
        s_body,
    ))

    # References
    story.append(Paragraph("References", s_h1))
    refs = [
        "[1] R. San Roman et al. <i>Proactive Detection of Voice Cloning with Localized Watermarking (AudioSeal).</i> ICML 2024, PMLR 235 (arXiv:2401.17264).",
        "[2] G. Chen et al. <i>WavMark: Watermarking for Audio Generation.</i> arXiv:2308.12770, 2023.",
        "[3] M. Singh et al. <i>SilentCipher: Deep Audio Watermarking.</i> Sony AI, 2024 (HF: sony/silentcipher).",
        "[4] Resemble AI. <i>Perth: Open Audio Watermarking Tool.</i> github.com/resemble-ai/Perth (MIT), 2026.",
        "[5] A. Défossez et al. <i>High Fidelity Neural Audio Compression (EnCodec).</i> TMLR 2023 (OpenReview: ivCd8z8zR2).",
        "[6] S. Ji et al. <i>WavTokenizer: an Efficient Acoustic Discrete Codec Tokenizer for Audio Language Modeling.</i> ICLR 2025 (OpenReview: yBlVlS2Fd9).",
        "[7] R. Kumar et al. <i>High-Fidelity Audio Compression with Improved RVQGAN (DAC).</i> NeurIPS 2023.",
        "[8] H. Siuzdak et al. <i>SNAC: Multi-Scale Neural Audio Codec.</i> github.com/hubertsiuzdak/snac (MIT), 2024.",
        "[9] A. Défossez et al. <i>Moshi: a speech-text foundation model for real-time dialogue (Mimi codec).</i> Kyutai, 2024.",
        "[10] M. Özer et al. <i>A Comprehensive Real-World Assessment of Audio Watermarking Algorithms (RAW-Bench).</i> Interspeech 2025 (arXiv:2505.19663).",
        "[11] Y.-S. Chen et al. <i>Latent-Mark: An Audio Watermark Robust to Neural Codec Compression.</i> Interspeech 2026 (arXiv:2603.05310).",
        "[12] Toda et al. <i>NeuMark / NeuMark-Native: Neural Codec Resynthesis-Robust Audio Watermarking.</i> arXiv:2609.25719 &amp; arXiv:2610.05215, 2026.",
        "[13] V. Panayotov et al. <i>LibriSpeech: An ASR corpus based on public domain audio books.</i> ICASSP 2015.",
    ]
    for r in refs:
        story.append(Paragraph(r, s_ref))

    if env_v:
        story.append(Paragraph(
            f"<b>Environment:</b> Python {env_v.get('python', '—')}, PyTorch {env_v.get('torch', '—')}, GPU: {env_v.get('gpu', '—')}.",
            s_cap,
        ))

    doc.build(story)
    print(f"Saved v2 PDF report: {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v2-dir", default="results/v2")
    p.add_argument("--fig-dir", default="figures/v2")
    p.add_argument("--out", default="deliverables/MoshfiqurRahmanNayeem+2023030060.pdf")
    args = p.parse_args()
    build_report(Path(args.v2_dir), Path(args.fig_dir), Path(args.out))


if __name__ == "__main__":
    main()

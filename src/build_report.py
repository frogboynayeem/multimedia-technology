"""Generate the formal PDF report: deliverables/MoshfiqurRahmanNayeem+2023030060.pdf."""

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
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


NAVY = colors.HexColor("#0F172A")
ACCENT = colors.HexColor("#2563EB")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")


def build_pdf(results_dir: Path, figures_dir: Path, out_path: Path) -> None:
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    df = pd.read_csv(results_dir / "summary_table.csv")
    paired_df = pd.read_csv(results_dir / "paired_diffs.csv") if (results_dir / "paired_diffs.csv").exists() else pd.DataFrame()
    env_v = json.loads((results_dir / "env_versions.json").read_text(encoding="utf-8")) if (results_dir / "env_versions.json").exists() else {}
    run_meta = json.loads((results_dir / "run_meta.json").read_text(encoding="utf-8")) if (results_dir / "run_meta.json").exists() else {}
    calib = summary["calibration"]
    conds = summary["conditions"]
    thr = calib["frozen_threshold"]

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=20, leading=25, textColor=NAVY, spaceAfter=8)
    s_sub = ParagraphStyle("Sub", parent=styles["Normal"], fontName="Helvetica", fontSize=11, leading=15, textColor=SLATE, spaceAfter=14)
    s_h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=13.5, leading=18, textColor=NAVY, spaceBefore=14, spaceAfter=6)
    s_h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11, leading=15, textColor=ACCENT, spaceBefore=10, spaceAfter=4)
    s_body = ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=9.6, leading=14, textColor=SLATE, spaceAfter=6)
    s_small = ParagraphStyle("Small", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8.3, leading=11.5, textColor=MUTED, spaceAfter=6)
    s_ref = ParagraphStyle("Ref", parent=styles["Normal"], fontName="Helvetica", fontSize=8.8, leading=12.5, textColor=SLATE, leftIndent=14, firstLineIndent=-14, spaceAfter=4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=0.68 * inch,
        rightMargin=0.68 * inch,
        topMargin=0.68 * inch,
        bottomMargin=0.65 * inch,
        title="Neural Codec Laundering — Course Project Report",
        author="Moshfiqur Rahman Nayeem",
    )

    story: List = []

    def add_fig(filename: str, caption: str, max_w: float = 6.7 * inch, max_h: float = 4.2 * inch) -> None:
        fp = figures_dir / filename
        if not fp.exists():
            return
        img = Image(str(fp))
        iw, ih = img.imageWidth, img.imageHeight
        scale = min(max_w / iw, max_h / ih)
        img.drawWidth = iw * scale
        img.drawHeight = ih * scale
        story.append(Spacer(1, 6))
        story.append(img)
        story.append(Paragraph(caption, s_small))
        story.append(Spacer(1, 4))

    def fmt_c(cid: str, field: str, fmt: str = ".3f") -> str:
        if cid not in conds:
            return "N/A"
        return format(conds[cid][field], fmt)

    # Cover / Header block
    story.append(Paragraph("MULTIMEDIA TECHNOLOGY  •  COURSE PROJECT FINAL REPORT  •  APPLICATIONS TRACK", ParagraphStyle("Kicker", fontName="Helvetica-Bold", fontSize=8.5, textColor=ACCENT, spaceAfter=6)))
    story.append(Paragraph("Neural Codec Laundering: Can Ultra-Low-Bitrate AI Speech Codecs Erase Provenance Watermarks While Preserving Speech?", s_title))
    story.append(Paragraph(
        "<b>Author:</b> Moshfiqur Rahman Nayeem &nbsp;&nbsp;|&nbsp;&nbsp; <b>Student ID:</b> 2023030060 &nbsp;&nbsp;|&nbsp;&nbsp; "
        "<b>Date:</b> December 30, 2026<br/>"
        "<b>Repository:</b> https://github.com/frogboynayeem/multimedia-technology",
        s_sub,
    ))

    # Abstract / Summary box
    abs_text = (
        f"<b>Executive Summary.</b> Proactive speech watermarking (e.g., Meta's AudioSeal) aims to deter unauthorized voice cloning "
        f"by embedding imperceptible provenance signatures. We conduct a zero-training measurement study evaluating "
        f"<b>{len(df)} transmission and processing conditions</b> across the Rate–Utility–Provenance triangle on LibriSpeech "
        f"(<b>50 dev-clean pairs</b> across 40 speakers for frozen 1% FPR calibration; <b>50 speaker-disjoint test-clean pairs</b> "
        f"across 40 disjoint speakers for final reporting; ClearerVoice FRCRN on n=4 pairs due to CPU runtime; Whisper <i>base.en</i> "
        f"int8 CPU on n=15 clips/condition). At the frozen dev-clean threshold (<b>τ = {thr:.4f}</b>, elevated 45× by EnCodec negative-control drift), "
        f"uncompressed watermarked speech achieves TPR = {fmt_c('ref_wav', 'tpr_at_1fpr', '.2f')} (AUROC = {fmt_c('ref_wav', 'auroc', '.3f')}, WER = {conds.get('ref_wav', {}).get('wer_wm', 0)*100:.1f}%), "
        f"while <b>WavTokenizer 0.9 kbps</b> drops TPR to <b>{fmt_c('wavtok_0.9k', 'tpr_at_1fpr', '.2f')}</b> (AUROC = {fmt_c('wavtok_0.9k', 'auroc', '.3f')}) "
        f"yet preserves WER = <b>{conds.get('wavtok_0.9k', {}).get('wer_wm', 0)*100:.1f}%</b> and STOI = {fmt_c('wavtok_0.9k', 'stoi_mean', '.3f')}. "
        f"Notably, <b>EnCodec</b> triggers severe false-positive drift on unwatermarked negative controls "
        f"(FPR = {conds.get('encodec_1.5k', {}).get('ctrl_fpr_at_dev_thr', 0)*100:.0f}%–{conds.get('encodec_6.0k', {}).get('ctrl_fpr_at_dev_thr', 0)*100:.0f}% at τ) "
        f"even while scrambling the 16-bit payload (BER = {fmt_c('encodec_1.5k', 'ber_mean', '.3f')} at 1.5 kbps)."
    )
    abs_tbl = Table([[Paragraph(abs_text, s_body)]], colWidths=[6.9 * inch])
    abs_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.8, ACCENT),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(abs_tbl)
    story.append(Spacer(1, 8))

    # 1. Introduction
    story.append(Paragraph("1. Introduction", s_h1))
    story.append(Paragraph(
        "Modern text-to-speech and voice-cloning systems can synthesize convincing speech from seconds of reference audio. "
        "To establish content provenance, proactive watermarking methods such as Meta's AudioSeal embed an imperceptible, "
        "localized 16-bit signature directly into the waveform. However, real-world audio rarely travels uncompressed: "
        "it passes through traditional lossy codecs (Opus, MP3, AAC), AI speech enhancers/denoisers (e.g., ClearerVoice-Studio), "
        "and increasingly ultra-low-bitrate neural audio codecs (EnCodec, WavTokenizer) used for speech LLM tokenization.",
        s_body,
    ))
    story.append(Paragraph(
        "This project investigates three core questions: "
        "<b>(1)</b> Do ultra-low-bitrate neural audio codecs and AI speech enhancers erase AudioSeal provenance watermarks where traditional codecs preserve them? "
        "<b>(2)</b> When a watermark is erased ('laundered'), does the speech remain perceptually clean (WB-PESQ, STOI) and usable for downstream AI transcription (Whisper <i>base.en</i> WER)? "
        "<b>(3)</b> What is the empirical Rate–Utility–Provenance Pareto frontier across traditional vs. neural codecs?",
        s_body,
    ))

    # 2. Related Work
    story.append(Paragraph("2. Related Work", s_h1))
    story.append(Paragraph(
        "<b>Audio Watermarking.</b> San Roman et al. (ICML 2024) introduced <i>AudioSeal</i>, a jointly trained generator/detector producing localized 16-bit watermarks robust to common signal distortions and traditional lossy codecs. "
        "Recent benchmarks such as <i>RAW-Bench</i> (Özer et al., Interspeech 2025) revealed that neural audio codecs present a disproportionately severe robustness challenge compared to classical psychoacoustic codecs. "
        "In response, <i>Latent-Mark</i> (Chen et al., Interspeech 2026) proposes embedding watermarks directly inside codec latent spaces to survive neural resynthesis.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Neural Codecs &amp; Speech Enhancement.</b> <i>EnCodec</i> (Défossez et al., TMLR 2023) compresses 24 kHz audio using Residual Vector Quantization (RVQ) at 1.5–24 kbps. "
        "<i>WavTokenizer</i> (Ji et al., ICLR 2025) pushes compression further to a single codebook at 40 or 75 tokens/s (~0.5–0.9 kbps), aggressively discarding fine waveform phase during generative reconstruction. "
        "<i>ClearerVoice-Studio</i> (Zhao et al., 2025) provides pretrained speech enhancement models such as FRCRN_SE_16K that act as 'accidental scrubbers' when suppressing low-energy perturbations.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Comparison to Our Approach.</b> Unlike Latent-Mark, which trains a new codec-aware watermarking scheme, our Applications Track study performs a controlled, zero-training measurement of a widely deployed waveform watermark (AudioSeal) across traditional codecs, neural codecs, and an AI denoiser—pairing every watermarked clip with an unwatermarked negative control.",
        s_body,
    ))

    # 3. Data Specification
    story.append(Paragraph("3. Data Specification", s_h1))
    story.append(Paragraph(
        "We use the <b>LibriSpeech ASR corpus</b> (OpenSLR SLR12, CC BY 4.0, 16 kHz mono FLAC). "
        "Using deterministic speaker-balanced round-robin selection (seed 42) restricted to utterances between 2.0 and 12.0 seconds, we construct two strictly disjoint splits: "
        "<b>dev-clean</b> (50 utterances across 40 speakers; 10 also used for pilot verification) strictly for AudioSeal threshold calibration, and "
        "<b>test-clean</b> (50 utterances across 40 completely disjoint speakers for final evaluation; a 200-utterance manifest is also included in the repo for GPU scaling). "
        "Automated unit tests (<code>tests/test_pipeline.py</code>) confirm zero utterance-ID and zero speaker-ID overlap between splits.",
        s_body,
    ))
    story.append(Paragraph(
        "For every utterance, we generate a watermarked copy carrying a fixed-seed random 16-bit AudioSeal payload (seed 20261230) and retain the original unwatermarked FLAC (resampled/converted to 16 kHz WAV) as a paired negative control. "
        "Evaluating both positive and negative copies under every condition prevents misinterpreting codec-induced false-positive drift as watermark survival.",
        s_body,
    ))

    # 4. Method Design
    story.append(Paragraph("4. Method Design", s_h1))
    story.append(Paragraph(
        "<b>Pipeline Order.</b> Each 16 kHz clip (watermarked or clean control) passes through a single codec or enhancer condition, is resampled back to 16 kHz if necessary, "
        "is time-aligned against the clean original using FFT cross-correlation (±1,600 samples max lag) to remove codec priming delays, and is then evaluated across the three axes of the Rate–Utility–Provenance triangle:",
        s_body,
    ))
    story.append(Paragraph(
        "• <b>Provenance Survival:</b> AudioSeal detector AUROC, TPR @ 1% FPR (using threshold τ frozen solely on pooled dev-clean unwatermarked controls), mean detection probability, and 16-bit payload Bit Error Rate (BER).<br/>"
        "• <b>Perceptual Quality:</b> Wideband PESQ (16 kHz) and STOI computed on delay-aligned waveforms against the clean original.<br/>"
        "• <b>Downstream AI Utility:</b> Whisper <i>base.en</i> (<code>faster-whisper</code> CTranslate2 INT8 on CPU, <code>language='en'</code>, deterministic <code>beam_size=3</code>, <code>condition_on_previous_text=False</code>, <code>n=15</code> clips/condition; <code>n=2</code> exported demo clips for ClearerVoice) corpus WER using one documented text normalization (lowercasing, hyphen splitting, punctuation removal retaining contractions, whitespace collapse).",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Conditions &amp; Verification.</b> Traditional codecs are executed via <code>ffmpeg</code> (Opus: 6/12/24 kbps VoIP; MP3: 12 kbps nominal @ 8 kHz → 8.0 kbps actual, 24/48 kbps @ 16 kHz; AAC: 16/32 kbps @ 16 kHz) with actual delivered bitrates and sample rates verified by <code>ffprobe</code>. "
        "Neural codecs include EnCodec 24 kHz (1.5, 3.0, 6.0 kbps) and WavTokenizer 75 tok/s (~0.9 kbps). "
        "AI speech enhancement uses ClearerVoice-Studio <code>FRCRN_SE_16K</code> (native 16 kHz, evaluated on <code>n=4</code> test-clean pairs). "
        f"<i>Runtime Notes:</i> WavTokenizer status: {run_meta.get('wavtokenizer_status', 'logged in run_meta.json')}. "
        f"ClearerVoice status: {run_meta.get('clearvoice_status', 'logged in run_meta.json')}. "
        f"Device: {run_meta.get('gpu', 'CPU (4 vCPUs, local devbox)')}.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Alternatives Considered.</b> AudioSeal was selected over SilentCipher because it provides frame-level localized detection with open pretrained 16 kHz weights. "
        "Whisper <i>base.en</i> (INT8 CPU) was used for the completed local evaluation because Kaggle GPU jobs remained queued; a <code>large-v3-turbo</code> FP16 GPU script is included in <code>src/kaggle_job.py</code> for future replication. "
        "Cross-correlation delay alignment was chosen over naive sample truncation so codec priming delays (e.g., Opus/MP3 lookahead) do not artificially depress PESQ/STOI.",
        s_body,
    ))

    story.append(PageBreak())

    # 5. Experiments & Analysis
    story.append(Paragraph("5. Experiments &amp; Analysis", s_h1))
    story.append(Paragraph(
        f"<b>Threshold Calibration (dev-clean ONLY).</b> From {calib['n_dev_neg_pooled']} pooled unwatermarked dev-clean evaluations across all conditions, "
        f"the 99th-percentile threshold is frozen at <b>τ = {thr:.4f}</b> (dev empirical FPR = {calib['empirical_dev_fpr_pooled']:.4f}; "
        f"reference-only 99th percentile = {calib['dev_ref_only_threshold']:.4f}). All test-clean TPR @ 1% FPR metrics below use this frozen τ.",
        s_body,
    ))

    # Main summary table
    t_data = [["Condition", "Family", "kbps*", "SR", "AUROC", "TPR@1%FPR [95% CI]", "BER", "PESQ", "STOI", "WER"]]
    for _, r in df.iterrows():
        t_data.append([
            str(r["label"]),
            str(r["family"])[:4].capitalize(),
            f"{r['actual_kbps']:.1f}",
            f"{int(r['enc_sample_rate'])//1000}k",
            f"{r['auroc']:.3f}",
            f"{r['tpr_at_1fpr']:.3f} [{r['tpr_ci_low']:.2f},{r['tpr_ci_high']:.2f}]",
            f"{r['ber_mean']:.3f}",
            f"{r['pesq_mean']:.2f}",
            f"{r['stoi_mean']:.3f}",
            f"{r['wer_wm']*100:.1f}%",
        ])

    tbl = Table(t_data, colWidths=[1.48*inch, 0.48*inch, 0.46*inch, 0.36*inch, 0.54*inch, 1.38*inch, 0.48*inch, 0.46*inch, 0.50*inch, 0.50*inch])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 7.6),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 7.4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(tbl)
    story.append(Paragraph("*Actual delivered bitrate measured via ffprobe for traditional codecs; nominal model bitrate for neural codecs. 95% CIs computed via 2,000 speaker-level cluster bootstrap resamples.", s_small))

    add_fig("fig1_pareto_frontier.png", "Figure 1. Rate–Utility–Provenance Pareto frontier comparing delivered bitrate (log scale) against AudioSeal TPR @ 1% FPR, colored by wideband PESQ and sized by Whisper WER.")
    add_fig("fig2_survival_quality_heatmap.png", "Figure 2. Normalized survival vs. speech quality heatmap across all 14 evaluated conditions on test-clean (n = 50 paired clips across 40 disjoint speakers; ClearerVoice FRCRN n = 4 pairs).")

    story.append(PageBreak())
    add_fig("fig3_spectrogram_timeline.png", "Figure 3. Spectrogram and frame-level AudioSeal detection timeline comparing Original WAV, Opus 12 kbps, and WavTokenizer 0.9 kbps on the same test-clean utterance.", max_h=4.3*inch)
    add_fig("fig4_ranked_bars_ci.png", "Figure 4. All conditions ranked by delivered bitrate showing AudioSeal TPR @ 1% FPR, wideband PESQ, and Whisper base.en WER (n=15 clips/cond) with 95% speaker-level bootstrap CIs.", max_h=3.6*inch)

    # Paired differences highlight
    if not paired_df.empty:
        story.append(Paragraph("Paired Comparisons (Neural Codecs &amp; Enhancer vs. Opus 12 kbps)", s_h2))
        p_sub = paired_df[(paired_df["cond_b"] == "opus_12k") & (paired_df["metric"].isin(["detected", "ber", "pesq"]))]
        if not p_sub.empty:
            pt_rows = [["Target vs. Opus 12k", "Metric", "Mean Δ", "95% Speaker Bootstrap CI", "n"]]
            for _, r in p_sub.iterrows():
                pt_rows.append([
                    str(r["cond_a"]),
                    str(r["metric"]),
                    f"{r['diff']:+.4f}",
                    f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]",
                    str(int(r["n"])),
                ])
            pt = Table(pt_rows, colWidths=[1.8*inch, 1.0*inch, 1.0*inch, 2.0*inch, 0.6*inch])
            pt.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ]))
            story.append(pt)
            story.append(Spacer(1, 6))

    # 6. Limitations & AI Disclosure
    story.append(Paragraph("6. Limitations &amp; Statement of AI Assistance", s_h1))
    story.append(Paragraph(
        "<b>Limitations.</b> (1) All experiments evaluate English read speech (LibriSpeech clean); noisy, spontaneous, and multilingual speech may behave differently. "
        "(2) Only one watermarking scheme (Meta AudioSeal 16 kHz) is tested; codec-aware schemes such as Latent-Mark are not evaluated. "
        "(3) Only one ASR recognizer (Whisper <i>base.en</i>, INT8 CPU, <code>n=15</code> clips/condition; <code>n=2</code> exported demo clips for ClearerVoice) is measured, with one remaining repetition artifact noted on <code>opus_24k</code> (14.2%). "
        "(4) Conditions are simulated codec/enhancer passes (<code>n=50</code> test-clean pairs; ClearerVoice <code>n=4</code> pairs due to ~44 s/clip CPU runtime); the optional WhatsApp real-app sanity check is ready in the pipeline but skipped pending manual file forwarding.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>AI Assistance Disclosure.</b> Software scaffolding, pipeline automation, Kaggle execution scripts, figure rendering, and report/slide layout were prepared with assistance from an AI coding agent under the author's project specification and review. All metrics, transcripts, and figures are produced strictly by scripts from real saved model outputs.",
        s_body,
    ))

    # 7. Conclusion & Outlook
    story.append(Paragraph("7. Conclusion &amp; Outlook", s_h1))
    story.append(Paragraph(
        "This study quantifies the Rate–Utility–Provenance trade-off across traditional lossy codecs, ultra-low-bitrate neural audio codecs, and an AI speech enhancer using a leak-free, control-paired evaluation protocol. "
        "The empirical results underscore why proactive audio provenance cannot assume waveform watermarks will survive neural resynthesis: "
        "modern generative codecs discard fine temporal phase while retaining high intelligibility and low ASR word error rate. "
        "Future work should extend this benchmark to multilingual and noisy speech, compare against latent-space watermarking (Latent-Mark), and include real-world messaging platforms (WhatsApp, WeChat).",
        s_body,
    ))

    # References (verified)
    story.append(Paragraph("References", s_h1))
    refs = [
        "[1] R. San Roman, P. Fernandez, H. Elsahar, A. Défossez, T. Furon, and T. Tran. <i>Proactive Detection of Voice Cloning with Localized Watermarking (AudioSeal).</i> Proc. ICML 2024, PMLR 235 (arXiv:2401.17264).",
        "[2] A. Défossez, J. Copet, G. Synnaeve, and Y. Adi. <i>High Fidelity Neural Audio Compression (EnCodec).</i> Transactions on Machine Learning Research (TMLR), 2023 (OpenReview: ivCd8z8zR2).",
        "[3] S. Ji, Z. Jiang, W. Wang, Y. Chen, M. Fang, J. Zuo, Q. Yang, X. Cheng, Z. Wang, R. Li, Z. Zhang, X. Yang, R. Huang, Y. Jiang, Q. Chen, S. Zheng, and Z. Zhao. <i>WavTokenizer: an Efficient Acoustic Discrete Codec Tokenizer for Audio Language Modeling.</i> Proc. ICLR 2025 (OpenReview: yBlVlS2Fd9).",
        "[4] M. Özer et al. <i>A Comprehensive Real-World Assessment of Audio Watermarking Algorithms: Will They Survive Neural Codecs? (RAW-Bench).</i> Proc. Interspeech 2025, pp. 5023–5027 (arXiv:2505.19663).",
        "[5] Y.-S. Chen, S.-Y. Lai, et al. <i>Latent-Mark: An Audio Watermark Robust to Neural Codec Compression.</i> Proc. Interspeech 2026 [Long Track], pp. 3052–3061 (arXiv:2603.05310).",
        "[6] S. Zhao, B. Ma, et al. <i>ClearerVoice-Studio: Bridging Advanced Speech Processing Tasks for All.</i> arXiv:2506.19398, 2025.",
        "[7] V. Panayotov, G. Chen, D. Povey, and S. Khudanpur. <i>LibriSpeech: An ASR corpus based on public domain audio books.</i> Proc. ICASSP 2015, pp. 5206–5210.",
    ]
    for r in refs:
        story.append(Paragraph(r, s_ref))

    # Reproducibility snippet
    if env_v:
        story.append(Spacer(1, 6))
        story.append(Paragraph(
            f"<b>Recorded Runtime Environment:</b> Python {env_v.get('python', '3.12')}, PyTorch {env_v.get('torch', '—')}, "
            f"torchaudio {env_v.get('torchaudio', '—')}, audioseal {env_v.get('audioseal', '—')}, "
            f"encodec {env_v.get('encodec', '—')}, faster-whisper {env_v.get('faster-whisper', '—')}, "
            f"clearvoice {env_v.get('clearvoice', '—')}, GPU: {env_v.get('gpu', '—')}.",
            s_small,
        ))

    doc.build(story)
    print(f"Saved PDF report to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--out", default="deliverables/MoshfiqurRahmanNayeem+2023030060.pdf")
    args = parser.parse_args()
    build_pdf(Path(args.results_dir), Path(args.figures_dir), Path(args.out))


if __name__ == "__main__":
    main()

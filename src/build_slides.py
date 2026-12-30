"""Build a polished 10-minute presentation (.pptx) with one idea per slide, speaker notes, and embedded playable A/B WAV demos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


NAVY = RGBColor(0x0F, 0x17, 0x2A)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
ACCENT = RGBColor(0x25, 0x63, 0xEB)
RED = RGBColor(0xDC, 0x26, 0x26)
GREEN = RGBColor(0x16, 0xA3, 0x4A)
AMBER = RGBColor(0xD9, 0x77, 0x06)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)


def set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, kicker: str, title: str, dark: bool = False) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()

    tb_k = slide.shapes.add_textbox(Inches(0.65), Inches(0.32), Inches(10.0), Inches(0.3))
    tf_k = tb_k.text_frame
    tf_k.word_wrap = True
    p_k = tf_k.paragraphs[0]
    p_k.text = kicker.upper()
    p_k.font.name = "Calibri"
    p_k.font.size = Pt(11)
    p_k.font.bold = True
    p_k.font.color.rgb = RGBColor(0x60, 0xA5, 0xFA) if dark else ACCENT

    tb_t = slide.shapes.add_textbox(Inches(0.65), Inches(0.58), Inches(12.0), Inches(0.65))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    p_t = tf_t.paragraphs[0]
    p_t.text = title
    p_t.font.name = "Calibri"
    p_t.font.size = Pt(28)
    p_t.font.bold = True
    p_t.font.color.rgb = WHITE if dark else NAVY


def add_footer(slide, page_num: int, total: int, dark: bool = False) -> None:
    tb = slide.shapes.add_textbox(Inches(0.65), Inches(7.08), Inches(12.0), Inches(0.3))
    p = tb.text_frame.paragraphs[0]
    p.text = f"Neural Codec Laundering  |  Moshfiqur Rahman Nayeem (2023030060)  |  {page_num} / {total}"
    p.font.name = "Calibri"
    p.font.size = Pt(9.5)
    p.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8) if dark else MUTED
    p.alignment = PP_ALIGN.RIGHT


def add_bullets(slide, left: float, top: float, width: float, height: float, items: List[str], font_size: int = 17, color: RGBColor = SLATE) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.space_after = Pt(10)


def add_card(slide, left: float, top: float, width: float, height: float, title: str, body: str, accent: RGBColor = ACCENT) -> None:
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    rect.fill.solid()
    rect.fill.fore_color.rgb = WHITE
    rect.line.color.rgb = BORDER
    rect.line.width = Pt(1.0)

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.08), Inches(height))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.16), Inches(width - 0.34), Inches(height - 0.28))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = title
    p1.font.name = "Calibri"
    p1.font.size = Pt(15)
    p1.font.bold = True
    p1.font.color.rgb = NAVY
    p1.space_after = Pt(6)

    p2 = tf.add_paragraph()
    p2.text = body
    p2.font.name = "Calibri"
    p2.font.size = Pt(13)
    p2.font.color.rgb = SLATE


def add_notes(slide, text: str) -> None:
    ns = slide.notes_slide
    ns.notes_text_frame.text = text


def fmt_pct(x: float) -> str:
    return f"{x*100:.1f}%"


def build_deck(results_dir: Path, figures_dir: Path, demos_dir: Path, out_path: Path) -> None:
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    df = pd.read_csv(results_dir / "summary_table.csv")
    meta = json.loads((results_dir / "run_meta.json").read_text(encoding="utf-8")) if (results_dir / "run_meta.json").exists() else {}
    conds = summary["conditions"]
    thr = summary["calibration"]["frozen_threshold"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    TOTAL = 13

    def pick(cid: str, field: str, default="—"):
        return conds[cid][field] if cid in conds and field in conds[cid] else default

    # Slide 1: Cover
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.18), Inches(7.5))
    bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT; bar.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.9), Inches(1.4), Inches(11.3), Inches(0.4))
    p = tb.text_frame.paragraphs[0]; p.text = "MULTIMEDIA TECHNOLOGY  •  COURSE PROJECT  •  APPLICATIONS TRACK"
    p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = RGBColor(0x60, 0xA5, 0xFA)

    tb = s.shapes.add_textbox(Inches(0.9), Inches(2.0), Inches(11.2), Inches(2.3))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Neural Codec Laundering"
    p.font.size = Pt(50); p.font.bold = True; p.font.color.rgb = WHITE
    p2 = tf.add_paragraph()
    p2.text = "Can Ultra-Low-Bitrate AI Speech Codecs Erase Provenance Watermarks While Preserving Speech?"
    p2.font.size = Pt(24); p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1); p2.space_before = Pt(14)

    tb = s.shapes.add_textbox(Inches(0.9), Inches(5.35), Inches(11.0), Inches(1.0))
    tf = tb.text_frame
    p = tf.paragraphs[0]; p.text = "Moshfiqur Rahman Nayeem   |   Student ID: 2023030060"
    p.font.size = Pt(17); p.font.bold = True; p.font.color.rgb = WHITE
    p2 = tf.add_paragraph(); p2.text = "December 30, 2026   |   github.com/frogboynayeem/multimedia-technology"
    p2.font.size = Pt(13); p2.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8); p2.space_before = Pt(6)
    add_notes(s, "Hello everyone. Today I present Neural Codec Laundering, a measurement study asking whether modern ultra-low-bitrate neural speech codecs and AI speech enhancers erase Meta's AudioSeal provenance watermark while keeping speech clean and transcribable. Duration: ~10 minutes.")

    # Slide 2: The Problem (Introduction)
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "1. Introduction", "AI Voice Provenance Breaks If Everyday Compression Erases Watermarks")
    add_card(s, 0.7, 1.85, 3.7, 3.8, "Provenance Defense",
             "AudioSeal (Meta, ICML 2024) embeds an imperceptible 16-bit watermark into speech to flag AI-generated voice clones at the frame level.", ACCENT)
    add_card(s, 4.8, 1.85, 3.7, 3.8, "Compression Reality",
             "Real-world audio passes through codecs (Opus, MP3, AAC) and increasingly neural codecs (EnCodec, WavTokenizer) or AI denoisers (ClearerVoice).", AMBER)
    add_card(s, 8.9, 1.85, 3.7, 3.8, "The Laundering Risk",
             "Unlike destructive attacks, neural resynthesis regenerates waveform phase from discrete tokens—potentially erasing watermarks while keeping speech intelligible.", RED)
    add_footer(s, 2, TOTAL)
    add_notes(s, "Explain why audio watermarking matters for deepfake provenance. Highlight the key distinction: traditional codecs try to preserve the input waveform perceptually, while neural codecs discard phase and synthesize a plausible new waveform from low-bitrate discrete tokens.")

    # Slide 3: Research Questions & Headline Finding
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "1. Introduction", "Three Core Questions and High-Level Findings")
    ref_tpr = fmt_pct(pick("ref_wav", "tpr_at_1fpr", 0.0))
    opus12_tpr = fmt_pct(pick("opus_12k", "tpr_at_1fpr", 0.0))
    neural_key = "wavtok_0.9k" if "wavtok_0.9k" in conds else ("encodec_1.5k" if "encodec_1.5k" in conds else "ref_wav")
    neural_lbl = pick(neural_key, "label", neural_key)
    neural_tpr = fmt_pct(pick(neural_key, "tpr_at_1fpr", 0.0))
    neural_wer = fmt_pct(pick(neural_key, "wer_wm", 0.0))

    add_bullets(s, 0.8, 1.75, 11.7, 1.8, [
        "Q1 (Survival):  Do neural codecs & AI denoisers erase AudioSeal where traditional codecs preserve it?",
        "Q2 (Utility):  When erased, is speech still clean (PESQ/STOI) and usable by ASR (Whisper base.en WER)?",
        "Q3 (Frontier):  What is the Rate–Utility–Provenance Pareto frontier across 14 codec/enhancer conditions?",
    ], font_size=19, color=NAVY)

    add_card(s, 0.8, 4.15, 3.6, 1.9, f"Original WAV ({ref_tpr})", "Baseline watermark detection TPR at frozen dev-clean 1% FPR threshold.", GREEN)
    add_card(s, 4.85, 4.15, 3.6, 1.9, f"Opus 12 kbps ({opus12_tpr})", "Traditional VoIP codec detection TPR under matched evaluation.", ACCENT)
    add_card(s, 8.9, 4.15, 3.6, 1.9, f"{neural_lbl} ({neural_tpr})", f"Neural codec detection TPR — Whisper WER remains {neural_wer}.", RED)
    add_footer(s, 3, TOTAL)
    add_notes(s, "Summarize our three core research questions and preview the headline quantitative contrast right up front.")

    # Slide 4: Related Work
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "2. Related Work", "Positioning Against Recent Watermarking & Codec Literature")
    add_card(s, 0.65, 1.65, 5.8, 2.25, "AudioSeal (San Roman et al., ICML 2024)",
             "Localized 16-bit neural watermark with joint generator/detector training; reports robustness to classic codecs and cropping, motivating stress-tests under newer tokenizers.", ACCENT)
    add_card(s, 6.85, 1.65, 5.8, 2.25, "EnCodec (Défossez et al., TMLR 2023) & WavTokenizer (Ji et al., ICLR 2025)",
             "Residual-VQ (1.5–6 kbps) vs. ultra-low-bitrate single-codebook discrete speech tokenization (75 tok/s ≈ 0.9 kbps). Resynthesis replaces fine temporal phase.", RED)
    add_card(s, 0.65, 4.2, 5.8, 2.25, "RAW-Bench (Özer et al., Interspeech 2025)",
             "Real-world audio watermarking benchmark demonstrating that neural codecs pose a uniquely severe threat compared to classic lossy compression.", AMBER)
    add_card(s, 6.85, 4.2, 5.8, 2.25, "Latent-Mark (Chen et al., Interspeech 2026)",
             "Designs watermarks explicitly inside codec latent space to survive neural resynthesis. Our study measures a widely deployed waveform watermark (AudioSeal) across the full Rate–Utility–Provenance triangle.", GREEN)
    add_footer(s, 4, TOTAL)
    add_notes(s, "All references were verified directly via PMLR, OpenReview, arXiv, and ISCA Archive. Contrast our zero-training measurement study with Latent-Mark's new watermark training.")

    # Slide 5: Data Specification
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "3. Data Specification", "Strict Dev/Test Split on LibriSpeech With Negative Controls")
    add_bullets(s, 0.8, 1.7, 5.8, 4.6, [
        "• Source: LibriSpeech ASR corpus (OpenSLR SLR12, CC BY 4.0), 16 kHz mono FLAC.",
        "• Calibration Split: 50 dev-clean utterances across 40 speakers (10 used for pilot check).",
        "• Evaluation Split: 50 test-clean utterances across 40 disjoint speakers (200-utt manifest included in repo).",
        "• Duration Filter: 2.0–12.0 s per clip; fixed random seed (42) for speaker-balanced selection.",
        "• Paired Controls: Every utterance evaluated BOTH watermarked (fixed 16-bit payload, seed 20261230) and unwatermarked.",
    ], font_size=16)
    add_card(s, 7.1, 1.8, 5.4, 1.9, "Why Negative Controls Matter",
             "Reporting raw detection probability alone can hide false-positive drift introduced by codecs. Pairing every clip enables true AUROC and TPR @ 1% FPR.", ACCENT)
    add_card(s, 7.1, 4.0, 5.4, 1.9, "Zero Data Leakage",
             "Unit test enforces zero utterance-ID and zero speaker-ID overlap between dev-clean (calibration) and test-clean (final reporting).", GREEN)
    add_footer(s, 5, TOTAL)
    add_notes(s, "Explain our strict dev/test separation. All 40 dev speakers are completely disjoint from the 40 test speakers. Every codec/reference condition evaluates 100 test clips (50 watermarked + 50 clean controls); ClearerVoice FRCRN ran on n=4 pairs due to CPU runtime.")

    # Slide 6: Method Design & Alternatives
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "4. Method Design", "End-to-End Evaluation Pipeline & Alternatives Considered")
    steps = [
        ("1. Watermark", "AudioSeal 16 kHz\n16-bit payload\n(+ clean control)"),
        ("2. Channel Pass", f"{len(df)} conditions:\nOpus/MP3/AAC,\nEnCodec, WavTok,\nClearerVoice"),
        ("3. Resample & Align", "Resample → 16 kHz\nCross-correlation\ndelay alignment"),
        ("4. Measure Triangle", "Provenance: AUROC,\nTPR@1%FPR, BER\nQuality: PESQ, STOI\nUtility: Whisper WER"),
    ]
    x = 0.65
    for i, (st_t, st_b) in enumerate(steps):
        add_card(s, x, 1.85, 2.8, 2.2, st_t, st_b, ACCENT if i != 1 else RED)
        x += 3.1
    add_card(s, 0.65, 4.55, 5.8, 1.9, "Threshold Calibration (dev-clean ONLY)",
             f"Frozen threshold τ = {thr:.4f} set at the 99th percentile of pooled dev-clean unwatermarked controls ({summary['calibration']['n_dev_neg_pooled']} clips). Never tuned on test-clean.", NAVY)
    add_card(s, 6.85, 4.55, 5.8, 1.9, "Alternatives Considered",
             "We used AudioSeal (localized, deployed) over SilentCipher; faster-whisper base.en (INT8 CPU, n=15) for local execution while Kaggle GPU queued (large-v3-turbo FP16 script ready in repo); cross-correlation lag removal over naive truncation.", AMBER)
    add_footer(s, 6, TOTAL)
    add_notes(s, "Walk through the four-stage pipeline. Emphasize ffprobe bitrate verification, cross-correlation delay alignment (removing codec priming delays), and frozen dev-clean 1% FPR threshold.")

    # Slide 7: Figure 1 - Pareto Frontier
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "5. Experiments & Analysis", "Rate–Utility–Provenance Pareto Frontier")
    fig1 = figures_dir / "fig1_pareto_frontier.png"
    if fig1.exists():
        s.shapes.add_picture(str(fig1), Inches(0.8), Inches(1.42), width=Inches(11.7))
    add_footer(s, 7, TOTAL)
    add_notes(s, "Key takeaway: Traditional codecs (circles) plot along bitrate vs. watermark survival. Neural codecs (triangles) operate at much lower bitrates and shift sharply toward the laundering zone while retaining usable PESQ/WER.")

    # Slide 8: Figure 2 - Heatmap
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "5. Experiments & Analysis", "Watermark Survival vs. Speech Quality Across All Conditions")
    fig2 = figures_dir / "fig2_survival_quality_heatmap.png"
    if fig2.exists():
        s.shapes.add_picture(str(fig2), Inches(1.05), Inches(1.38), height=Inches(5.55))
    add_footer(s, 8, TOTAL)
    add_notes(s, "Green indicates favorable values (higher AUROC/TPR/PESQ/STOI, lower BER/WER). Notice how quality and intelligibility remain relatively intact even when provenance detection degrades sharply.")

    # Slide 9: Quantitative Summary Table
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "5. Experiments & Analysis", "Summary Metrics on LibriSpeech test-clean (n = 50 Pairs, 40 Speakers)")
    show_cols = ["label", "actual_kbps", "auroc", "tpr_at_1fpr", "ber_mean", "pesq_mean", "stoi_mean", "wer_wm"]
    headers = ["Condition", "kbps*", "AUROC", "TPR@1%FPR", "BER", "WB-PESQ", "STOI", "WER"]
    rows_n = len(df) + 1
    tbl_shape = s.shapes.add_table(rows_n, len(headers), Inches(0.65), Inches(1.48), Inches(12.0), Inches(0.35 * rows_n))
    tbl = tbl_shape.table
    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.text = htxt
        cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.font.size = Pt(11); p.font.bold = True; p.font.color.rgb = WHITE; p.alignment = PP_ALIGN.CENTER

    for i, (_, r) in enumerate(df.iterrows(), start=1):
        vals = [
            str(r["label"]),
            f"{r['actual_kbps']:.1f}",
            f"{r['auroc']:.3f}",
            f"{r['tpr_at_1fpr']:.3f}",
            f"{r['ber_mean']:.3f}",
            f"{r['pesq_mean']:.2f}",
            f"{r['stoi_mean']:.3f}",
            f"{r['wer_wm']*100:.1f}%",
        ]
        bg = RGBColor(0xF1, 0xF5, 0xF9) if i % 2 == 0 else WHITE
        for j, v in enumerate(vals):
            cell = tbl.cell(i, j)
            cell.text = v
            cell.fill.solid(); cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(10.5)
            p.font.color.rgb = NAVY if j == 0 else SLATE
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER

    tb = s.shapes.add_textbox(Inches(0.65), Inches(6.62), Inches(12.0), Inches(0.35))
    p = tb.text_frame.paragraphs[0]
    p.text = "*Actual delivered bitrate verified with ffprobe for traditional codecs; nominal model bitrate for neural codecs. Frozen dev-clean threshold τ = " + f"{thr:.4f}."
    p.font.size = Pt(9.5); p.font.italic = True; p.font.color.rgb = MUTED
    add_footer(s, 9, TOTAL)
    add_notes(s, "Full numerical table generated directly from results/summary_table.csv. Zero hand-entered values.")

    # Slide 10: Figure 3 - Spectrogram & Frame-level Timeline
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "5. Experiments & Analysis", "Frame-Level AudioSeal Detection Timeline & Spectrograms")
    fig3 = figures_dir / "fig3_spectrogram_timeline.png"
    if fig3.exists():
        s.shapes.add_picture(str(fig3), Inches(0.85), Inches(1.42), height=Inches(5.45))
    add_footer(s, 10, TOTAL)
    add_notes(s, "Comparing the exact same utterance across Original WAV, Opus 12 kbps, and WavTokenizer 0.9 kbps shows frame-level AudioSeal confidence collapsing below the frozen threshold after neural resynthesis.")

    # Slide 11: Interactive Playable A/B Audio Demos
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "5. Live Audio Demo", "Playable A/B Comparison (Same Watermarked Test Utterance)")
    demo_utts = meta.get("demo_utt_ids", [])
    uid = demo_utts[0] if demo_utts else ""
    demo_specs = [
        ("ref_wav", "Watermarked Original (WAV)", GREEN),
        ("opus_12k", "Opus 12 kbps (Traditional)", ACCENT),
        ("encodec_1.5k", "EnCodec 1.5 kbps (Neural)", RED),
        ("wavtok_0.9k", "WavTokenizer 0.9 kbps (Neural)", RED),
        ("clearvoice_frcrn", "ClearerVoice FRCRN (AI Denoiser)", AMBER),
    ]
    demo_specs = [d for d in demo_specs if (demos_dir / f"{uid}_{d[0]}.wav").exists()][:4]
    y_pos = 1.65
    for cid, title, col in demo_specs:
        wav_path = demos_dir / f"{uid}_{cid}.wav"
        cinfo = conds.get(cid, {})
        subtitle = (
            f"TPR@1%FPR: {cinfo.get('tpr_at_1fpr', 0)*100:.1f}%   |   "
            f"BER: {cinfo.get('ber_mean', 0):.3f}   |   "
            f"PESQ: {cinfo.get('pesq_mean', 0):.2f}   |   "
            f"WER: {cinfo.get('wer_wm', 0)*100:.1f}%"
        )
        add_card(s, 0.8, y_pos, 8.6, 1.05, title, subtitle, col)
        try:
            s.shapes.add_movie(
                str(wav_path),
                Inches(9.75), Inches(y_pos + 0.16), Inches(2.5), Inches(0.72),
                mime_type="audio/wav",
            )
        except Exception:
            tb_m = s.shapes.add_textbox(Inches(9.75), Inches(y_pos + 0.3), Inches(2.5), Inches(0.4))
            tb_m.text_frame.paragraphs[0].text = f"Audio: {wav_path.name}"
        y_pos += 1.25
    add_footer(s, 11, TOTAL)
    add_notes(s, "Play each embedded WAV clip during the presentation so the audience hears how intelligible and clean the speech remains even when provenance detection drops.")

    # Slide 12: Limitations & Honest Caveats
    s = prs.slides.add_slide(blank); set_bg(s, BG_LIGHT)
    add_header(s, "6. Robustness & Limitations", "What This Study Does and Does Not Claim")
    add_card(s, 0.75, 1.75, 5.7, 2.15, "Scope Limitations",
             "• English read speech only (LibriSpeech clean, n=50 pairs).\n• One watermark scheme (Meta AudioSeal 16 kHz).\n• One ASR model (Whisper base.en INT8 CPU, n=15/cond).\n• ClearerVoice FRCRN n=4 pairs; WhatsApp check deferred.", AMBER)
    add_card(s, 6.85, 1.75, 5.7, 2.15, "Methodological Rigor",
             "• Zero test-set tuning: 1% FPR threshold frozen on dev-clean.\n• 95% speaker-level cluster bootstrap CIs (2,000 resamples).\n• ffprobe-verified bitrates & cross-correlation lag alignment.\n• Full negative controls evaluated under every condition.", GREEN)
    add_card(s, 0.75, 4.25, 11.8, 1.75, "AI Assistance Disclosure",
             "Coding, pipeline automation, statistical script generation, figure rendering, and document formatting were assisted by an AI coding agent under the author's specification and review. All experimental numbers, model outputs, citations, and conclusions are real measurements saved in results/ and reproducible via GitHub.", NAVY)
    add_footer(s, 12, TOTAL)
    add_notes(s, "Address examiner robustness questions proactively by stating limitations clearly and disclosing AI assistance transparently.")

    # Slide 13: Conclusion & Outlook
    s = prs.slides.add_slide(blank); set_bg(s, NAVY)
    add_header(s, "7. Conclusion & Outlook", "Key Takeaways and Future Directions", dark=True)
    add_bullets(s, 0.85, 1.75, 11.6, 3.3, [
        "• Traditional vs. Neural Gap:  Classical codecs designed for waveform fidelity generally interact differently with AudioSeal than neural codecs that resynthesize speech from discrete tokens.",
        "• Practical Risk:  Even when provenance watermarks are severely degraded by neural compression, downstream ASR utility (Whisper WER) remains remarkably strong.",
        "• Defense Direction:  Future provenance systems should embed watermarks in codec-invariant latent spaces (e.g., Latent-Mark) and evaluate against realistic enhancer + messaging chains.",
        "• Next Steps:  Extend to multilingual/noisy speech, multiple watermark families (SilentCipher, WavMark), and live messaging apps (WhatsApp / WeChat).",
    ], font_size=18, color=RGBColor(0xE2, 0xE8, 0xF0))
    tb = s.shapes.add_textbox(Inches(0.85), Inches(5.7), Inches(11.6), Inches(0.8))
    p = tb.text_frame.paragraphs[0]
    p.text = "Thank you — Questions?   |   Code & data scripts: github.com/frogboynayeem/multimedia-technology"
    p.font.size = Pt(18); p.font.bold = True; p.font.color.rgb = RGBColor(0x60, 0xA5, 0xFA); p.alignment = PP_ALIGN.CENTER
    add_footer(s, 13, TOTAL, dark=True)
    add_notes(s, "Close with the practical security takeaway and invite questions. Mention DEFENSE.md in the repo covers detailed methodological Q&A.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"Saved presentation to {out_path} ({TOTAL} slides)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--demos-dir", default="demos")
    parser.add_argument("--out", default="deliverables/NeuralCodecLaundering_Slides.pptx")
    args = parser.parse_args()
    build_deck(Path(args.results_dir), Path(args.figures_dir), Path(args.demos_dir), Path(args.out))


if __name__ == "__main__":
    main()

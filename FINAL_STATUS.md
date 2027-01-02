# FINAL_STATUS.md — Neural Codec Laundering v2

**Date:** 2026-12-30  
**Author:** Moshfiqur Rahman Nayeem (`2023030060`)  
**Repository:** `https://github.com/frogboynayeem/multimedia-technology`

## 1. Completed (Verified from Saved Outputs)
- **Full AudioSeal Evaluation (`results/v2/scores_v2_merged.csv`):**
  - 500 `dev-clean` calibration pairs + 500 speaker-disjoint `test-clean` evaluation pairs × **16 conditions** (`32,000` rows).
  - Full downstream & perceptual suite on every `test-clean` clip: **`Whisper large-v3-turbo` FP16** (`0` ASR repetition loops), **`WavLM-SV`**, **WB-PESQ**, **STOI**, FFT cross-correlation lag alignment, `ffprobe`-verified bitrates.
- **Second Watermark — Resemble AI PerthNet (`results/v2/scores_v2_merged.csv`):**
  - 100 `dev-clean` + 100 `test-clean` pairs × **10 key conditions** (`4,000` rows).
  - Discovered detector × codec specific negative-control drift: **EnCodec** drifts AudioSeal (`FPR = 0.896` under clean-only threshold), while **MP3 8 kHz** drifts Perth (`FPR = 0.140`).
- **Third Watermark — WavMark (Supplementary `dev-clean` Check):**
  - 4/10 `dev-clean` conditions completed before Kaggle's 60-min cap (`800` rows): `ref_wav` `1.000`, `opus_24k` `1.000`, `opus_12k` `0.248`, `opus_6k` `0.000` (`neg = 0.000`).
- **Isolated Causal Ablations (`results/v2/local_ablations.csv`):**
  - 10/10 conditions × 50 speaker-disjoint `test-clean` pairs (`1,000` rows): shows **phase regeneration** (Griffin-Lim: mean det `0.053`, BER `0.320`, PESQ `3.63`, STOI `0.933`)—not resampling or 4 kHz low-pass filtering (`1.000`, BER `0.000`)—**sharply weakens** AudioSeal, reducing detection to **2% (`1/50`, `FPR = 0.000`)** under the pooled threshold (`τ = 0.3646`) and **36% (`18/50`, `FPR = 0.020`)** under the clean-only threshold (`τ = 0.0301`).
- **Statistical Rigor (`results/v2/analysis_v2` outputs):**
  - 3 threshold policies (`pooled`, `clean_only`, `per_condition`) calibrated on `dev-clean` only, with **measured test FPR beside every TPR**.
  - 2,000-resample speaker-level cluster bootstrap 95% CIs + Benjamini–Hochberg FDR correction (`results/v2/paired_diffs_v2.csv`).
- **Deliverables Generated & Visually Audited:**
  - `deliverables/MoshfiqurRahmanNayeem+2023030060.pdf` (impeccable-styled Read-mode report)
  - `deliverables/NeuralCodecLaundering_Slides.pptx` (14-slide presentation, one finding per slide, speaker notes, embedded v2 A/B audio demos)
  - `deliverables/MoshfiqurRahmanNayeem+2023030060_code.zip` (supplementary code archive)
  - `DEFENSE.md` (20 simple-English examiner Q&As + 1-page study sheet)
  - v1 archive preserved untouched in `results/v1/`.

## 2. Cut, Dropped, or Deferred (Honest Record)
- **`SilentCipher`:** Dropped after `AssertionError` in Kaggle smoke test.
- **`DAC` (Descript Audio Codec):** Dropped after `ModuleNotFoundError: No module named 'ffmpy'` in Kaggle smoke test.
- **`ViSQOL`:** Skipped (requires Bazel C++ build unavailable in environment).
- **`WavMark` `test-clean` matrix:** Deferred after `dev-clean` 4/10 conditions hit Kaggle's 60-min cap (~38 min per 5 conditions due to sliding-window decode).
- **`MUSAN` (10.5 GB) & `AISHELL-1` (14.9 GB):** Deferred to respect disk/session budgets; replaced by synthetic `1/f` pink noise at 10 dB and 0 dB SNR.
- **Live WhatsApp / WeChat audio check:** Deferred (requires human forwarding through mobile apps).

## 3. Items Needing a Human (Optional)
- **Live demo audio check:** Open `deliverables/NeuralCodecLaundering_Slides.pptx` in PowerPoint/Keynote to confirm audio playback works on your presentation laptop before presenting.
- **Optional real-app sanity check:** Forward the 6 clips in `results/v2_raw/demos_v2/` through WhatsApp/WeChat and re-score locally if desired.
- **Course portal upload:** Submit `MoshfiqurRahmanNayeem+2023030060.pdf` and `MoshfiqurRahmanNayeem+2023030060_code.zip` per the course deadline.

## 4. Kaggle Compute Used
- Total weekly GPU quota used across v1 + v2 runs: **~7.59h / 30h** (`27,311s`), zero active GPU sessions left running.

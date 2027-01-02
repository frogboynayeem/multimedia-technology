# Neural Codec Laundering

**Can Ultra-Low-Bitrate AI Speech Codecs Erase Provenance Watermarks While Preserving Speech?**

- **Author:** Moshfiqur Rahman Nayeem (Student ID: `2023030060`)
- **Course:** Multimedia Technology (Applications Track — zero model training)
- **Presentation Date:** December 30, 2026
- **Repository:** https://github.com/frogboynayeem/multimedia-technology

## Overview (v2 Study)

This measurement study evaluates how traditional and ultra-low-bitrate neural audio codecs affect proactive speech provenance watermarks on speaker-disjoint **LibriSpeech** splits (`36,800` merged evaluation rows + `1,000` isolated causal ablation rows; v1 results remain archived untouched in `results/v1/`).

### Watermarks Evaluated
- **AudioSeal** (Meta, ICML 2024, 16-bit payload): **16/16 conditions** × `500` `dev-clean` calibration pairs + `500` `test-clean` evaluation pairs (`32,000` rows).
- **PerthNet** (Resemble AI, 2026, binary implicit detector): **10/10 conditions** × `100` `dev-clean` + `100` `test-clean` pairs (`4,000` rows).
- **WavMark** (2023): **4/10 `dev-clean` conditions** completed before Kaggle's 60-min cap (`800` rows; reported as a supplementary check only).
- *Dropped in smoke test:* `SilentCipher` (`AssertionError`), `DAC` (`No module named 'ffmpy'`), `ViSQOL` (no Bazel build).

### Conditions (`16` total for AudioSeal)
- **Reference:** Uncompressed 16 kHz WAV (`256.0` kbps).
- **Traditional Codecs (`ffmpeg`, `ffprobe`-verified bitrates):**
  - Opus (`libopus`): `6.33`, `12.26`, `23.86` kbps
  - MP3 (`libmp3lame`): `8.00` kbps actual @ 8 kHz (nominal `12k`, MPEG-2.5 Layer III), `24.00`, `48.00` kbps
  - AAC (`aac`): `16.53`, `32.61` kbps
- **Neural Audio Codecs:**
  - EnCodec (24 kHz pretrained): `1.5`, `3.0`, `6.0`, `12.0` kbps
  - WavTokenizer (75 tok/s): `~0.90` kbps
  - SNAC (24 kHz): `~0.98` kbps
  - Kyutai Mimi: `~1.10` kbps
- **Isolated Causal Ablations (`results/v2/local_ablations.csv`, AudioSeal, `n=50` speaker-disjoint pairs):** resampling (`16→24→16k`, `16→8→16k`), Butterworth low-pass (`7`, `6`, `4` kHz), random STFT phase, **Griffin-Lim phase reconstruction (32 iters, original magnitude as target)**, and `1/f` pink noise (`10 dB`, `0 dB` SNR).

### Key Protocol Choices
- **Speaker-disjoint splits:** `dev-clean` (`500` utterances, `40` speakers, seed `42`) strictly for detector calibration; `test-clean` (`500` utterances, `40` disjoint speakers, seed `44`) strictly for evaluation. Zero overlap is enforced by `pytest`.
- **Negative controls & 3 threshold policies (target FPR = 1% on `dev-clean` only):** every watermarked clip is paired with an unwatermarked control under every condition. We report **pooled**, **clean-only**, and **per-condition** thresholds with **measured test FPR beside every TPR**.
- **Downstream & quality metrics:** `Whisper large-v3-turbo` FP16 (`beam_size=3`, `temperature=0.0`, `condition_on_previous_text=False`, `compression_ratio_threshold=2.2`, `0` repetition loops flagged), `microsoft/wavlm-base-plus-sv` speaker cosine similarity, WB-PESQ, STOI, and FFT cross-correlation lag alignment.
- **Statistics:** 2,000-resample speaker-level cluster bootstrap 95% CIs and Benjamini–Hochberg FDR correction across paired comparisons vs. `opus_12k`.

### Headline Findings (`test-clean`, pooled `τ_audioseal = 0.3646`)
- `wavtok_0.9k`, `snac_0.98k`, and `mimi_1.1k` drop both AudioSeal and Perth detection to **`TPR = 0.000`** (AudioSeal AUROC `0.448–0.512`), while speech remains intelligible (STOI `0.892–0.905`), speaker-preserving (WavLM-SV `0.954–0.966`), and transcribable (WER `3.6–6.5%`).
- **Detector × codec negative-control drift:** On AudioSeal, `encodec_1.5k` clean speech reaches **`FPR = 0.896`** under a clean-only threshold (`τ = 0.0301`), inflating the pooled threshold to `0.3646` (which cuts `mp3_12k` pooled TPR to `0.560` despite AUROC `0.9986`). On Perth, EnCodec has `0.000` FPR while `mp3_12k` (8 kHz) reaches `FPR = 0.140`.
- **Causal mechanism:** Resampling (`16→8→16k`) and `4 kHz` low-pass leave AudioSeal intact (`mean det. prob. = 1.000`, `BER = 0.000`), while **Griffin-Lim reconstruction sharply weakens AudioSeal** — mean detection probability drops to `0.053` (`BER = 0.320`, WB-PESQ `3.63`, STOI `0.933`), yielding **`TPR = 0.020` (1/50 = 2%, `FPR = 0.000`)** under the pooled threshold (`τ = 0.3646`) and **`TPR = 0.360` (18/50 = 36%, `FPR = 0.020`)** under the clean-only threshold (`τ = 0.0301`). Because Griffin-Lim output only approximates the target magnitude, this points to phase as the main factor rather than fully isolating it.

## Repository Structure

```
results/v2/
  scores_v2_merged.csv   # All 36,800 merged evaluation rows (AudioSeal + Perth + WavMark dev-clean)
  local_ablations.csv    # 1,000 isolated causal ablation & pink-noise rows (AudioSeal, n=50 pairs)
  summary_v2.csv         # Per-(watermark, condition) metrics & 3 threshold policies
  paired_diffs_v2.csv    # Speaker-level paired tests vs. opus_12k with BH-FDR q-values
  calibration_v2.json    # Frozen dev-clean 1% FPR thresholds per detector
  run_meta_v2.json       # Model IDs, scope, drops, and Kaggle GPU usage
results/v1/              # Archived v1 outputs (kept untouched)
src/
  ablations.py           # Resampling, low-pass, random phase, Griffin-Lim, pink noise, loop rule, BH-FDR
  analysis_v2.py         # Calibration (3 policies), bootstrap CIs, paired BH-FDR tests, WER
  figures_v2.py          # v2 Pareto, cross-watermark heatmap, threshold sensitivity, causal ablations
  build_report_v2.py     # Formal PDF report builder
  build_slides_v2.py     # 14-slide PPTX deck builder (speaker notes + embedded v2 A/B audio demos)
  check_claims.py        # Automated consistency verifier against results/v2/
  kaggle_v2_*.py         # Self-contained Kaggle GPU runners (AudioSeal, Perth, WavMark)
  package_zip.py         # Supplementary code ZIP packager
tests/test_pipeline.py   # 9 pytest unit tests (disjointness, alignment, loop detector, BH-FDR, AudioSeal)
deliverables/            # Final PDF report, PPTX deck, and code ZIP
```

## Regenerating Analysis, Figures, and Checks from Saved Scores

No GPU or dataset download is needed to reproduce every v2 table, figure, and verification check from the committed `results/v2/scores_v2_merged.csv`:

```bash
# 1. Run unit tests
python3 -m pytest -q tests/test_pipeline.py

# 2. Recompute summary tables, paired BH-FDR diffs, and frozen thresholds
python3 -m src.analysis_v2 --scores-csv results/v2/scores_v2_merged.csv --out-dir results/v2 --n-boot 2000

# 3. Regenerate v2 figures
python3 -m src.figures_v2 --results-dir results/v2 --out-dir figures/v2

# 4. Rebuild PDF report, PPTX slides, and code ZIP
python3 -m src.build_report_v2 --v2-dir results/v2 --fig-dir figures/v2 --out deliverables/MoshfiqurRahmanNayeem+2023030060.pdf
python3 -m src.build_slides_v2 --v2-dir results/v2 --fig-dir figures/v2 --demos-dir results/v2_raw/demos_v2 --out deliverables/NeuralCodecLaundering_Slides.pptx
python3 -m src.package_zip --out deliverables/MoshfiqurRahmanNayeem+2023030060_code.zip

# 5. Verify claims against saved outputs
python3 -m src.check_claims --results-dir results/v2 --docs README.md DEFENSE.md FINAL_STATUS.md
```

Notes: GPU inference ran on Kaggle (`src/kaggle_v2_*.py`) and requires packages not listed in `requirements.txt`. The manifests contain absolute `/home/antigravity/...` audio paths, and the `Makefile` targets still run the archived v1 pipeline.

## Dataset & Model Licenses

- **LibriSpeech (SLR12):** CC BY 4.0 (Panayotov et al., 2015)
- **AudioSeal:** MIT License (`facebookresearch/audioseal`)
- **PerthNet:** MIT License (`resemble-ai/Perth`)
- **WavMark:** MIT License (`wavmark`)
- **EnCodec:** MIT License (`facebook/encodec_24khz`)
- **WavTokenizer:** MIT License (`jishengpeng/WavTokenizer`, HF `novateur/WavTokenizer-medium-speech-75token`)
- **SNAC:** MIT License (`hubertsiuzdak/snac_24khz`)
- **Kyutai Mimi:** CC BY 4.0 (`kyutai/mimi`)
- **Whisper large-v3-turbo (`faster-whisper`):** MIT License (`deepdml/faster-whisper-large-v3-turbo-ct2`)
- **WavLM-SV:** MIT License (`microsoft/wavlm-base-plus-sv`)

No audio datasets, model checkpoints, temporary WAVs, or secrets are committed to this repository (only 6 small curated demo WAVs in `results/v2_raw/demos_v2/` for slide playback).

# Neural Codec Laundering

**Can Ultra-Low-Bitrate AI Speech Codecs Erase Provenance Watermarks While Preserving Speech?**

- **Author:** Moshfiqur Rahman Nayeem (Student ID: `2023030060`)
- **Course:** Multimedia Technology (Applications Track — zero model training)
- **Presentation Date:** December 30, 2026
- **Repository:** https://github.com/frogboynayeem/multimedia-technology

## Overview

This measurement study evaluates how 14 transmission and processing conditions affect the **Rate–Utility–Provenance triangle** for Meta's **AudioSeal** 16 kHz provenance watermark on **LibriSpeech**:

- **Reference:** Uncompressed 16 kHz WAV
- **Traditional Codecs (`ffmpeg`, verified with `ffprobe`):** Opus (6, 12, 24 kbps), MP3 (12 kbps @ 8 kHz, 24 & 48 kbps @ 16 kHz), AAC (16, 32 kbps)
- **Neural Audio Codecs:** EnCodec 24 kHz (1.5, 3.0, 6.0 kbps), WavTokenizer (75 tok/s, ~0.9 kbps; DAC 16 kHz fallback if install fails)
- **AI Speech Enhancer ("Accidental Scrubber"):** ClearerVoice-Studio `FRCRN_SE_16K` (native 16 kHz)

Every condition evaluates **both** watermarked clips (fixed-seed 16-bit payload) and matched unwatermarked negative controls on:
- **Calibration split:** 50 `dev-clean` utterances (40 speakers) — freezes the AudioSeal 1% FPR threshold strictly without touching test data.
- **Evaluation split:** 200 `test-clean` utterances (40 disjoint speakers) — reports AUROC, TPR @ 1% FPR, 16-bit payload BER, WB-PESQ, STOI, and Whisper large-v3-turbo WER with 95% speaker-level cluster bootstrap CIs.

## Repository Structure

```
configs/default.yaml     # Single source of truth (seeds, splits, 14 conditions, model IDs)
src/utils.py             # Seeding, WER text normalization, FFT cross-correlation lag alignment, ffprobe
src/data_prep.py         # Deterministic speaker-balanced LibriSpeech manifest builder
src/codecs.py            # ffmpeg Opus/MP3/AAC wrappers with ffprobe metadata verification
src/kaggle_job.py        # Self-contained GPU script executed on Kaggle (all codecs + AudioSeal + Whisper)
src/kaggle_runner.py     # Kaggle REST API uploader, launcher, poller, and downloader
src/analysis.py          # Dev-clean 1% FPR calibration, metrics, speaker-level bootstrap CIs, paired diffs
src/figures.py           # Pareto frontier, survival-vs-quality heatmap, spectrogram timeline, ranked CI bars
src/build_slides.py      # 10-minute PPTX deck with speaker notes & embedded playable A/B WAV demos
src/build_report.py      # Formal PDF report (MoshfiqurRahmanNayeem+2023030060.pdf)
src/package_zip.py       # Supplementary code ZIP packager (no datasets/secrets)
tests/test_pipeline.py   # Pytest checks (WER norm, delay alignment, seeding, dev/test disjointness, AudioSeal sanity)
results/                 # Saved CSV/JSON outputs and summary tables
figures/                 # Generated PNG plots
```

## Exact Reproduction Steps

```bash
# 1. Install local dependencies (ffmpeg + Python packages)
sudo apt-get install -y ffmpeg libsndfile1
pip install -r requirements.txt

# 2. Download & extract LibriSpeech dev-clean and test-clean outside the repo
mkdir -p /home/antigravity/data_cache
curl -fL -o /home/antigravity/data_cache/dev-clean.tar.gz https://openslr.elda.org/resources/12/dev-clean.tar.gz
curl -fL -o /home/antigravity/data_cache/test-clean.tar.gz https://openslr.trmal.net/resources/12/test-clean.tar.gz
tar -xzf /home/antigravity/data_cache/dev-clean.tar.gz -C /home/antigravity/data_cache/
tar -xzf /home/antigravity/data_cache/test-clean.tar.gz -C /home/antigravity/data_cache/

# 3. Generate deterministic manifests and run unit tests
make data
make test

# 4. Run GPU evaluation on Kaggle (requires KAGGLE_API_TOKEN)
python3 -m src.kaggle_runner --action all

# 5. Copy outputs into results/ and demos/, then regenerate tables, figures, slides, PDF, and ZIP
make run_eval
make figures
make slides
make report
make zip
```

## Dataset & Model Licenses

- **LibriSpeech (SLR12):** CC BY 4.0 (Panayotov et al., 2015)
- **AudioSeal:** MIT License (`facebookresearch/audioseal`)
- **EnCodec:** MIT License (`facebook/encodec_24khz`)
- **WavTokenizer:** MIT License (`jishengpeng/WavTokenizer`, HF `novateur/WavTokenizer-medium-speech-75token`)
- **ClearerVoice-Studio:** Apache-2.0 (`modelscope/ClearerVoice-Studio`, `FRCRN_SE_16K`)
- **Whisper large-v3-turbo (`faster-whisper`):** MIT License (`deepdml/faster-whisper-large-v3-turbo-ct2`)

No audio datasets, temporary WAVs, or secrets are committed to this repository.

# Project Status — Neural Codec Laundering

**Last updated:** 2026-12-30  
**Presentation date:** 2026-12-30  
**Student:** Moshfiqur Rahman Nayeem (`2023030060`)

## Completed
- [x] Stage 1: Capability check & course guidelines verification (`Final_Presentation&Report_(1).pdf`)
- [x] Verified all citations (AudioSeal ICML 2024, EnCodec TMLR 2023, WavTokenizer ICLR 2025, RAW-Bench Interspeech 2025, Latent-Mark Interspeech 2026, ClearerVoice-Studio 2025, LibriSpeech ICASSP 2015)
- [x] Installed `ffmpeg 6.1.1-3ubuntu5`, `libsndfile1`, PyTorch CPU, AudioSeal, EnCodec, WavTokenizer, ClearerVoice-Studio (`FRCRN_SE_16K`), `faster-whisper`, PESQ, STOI, jiwer, ReportLab, python-pptx
- [x] Downloaded & extracted LibriSpeech `dev-clean` & `test-clean` outside repo (`/home/antigravity/data_cache/`)
- [x] Built full pipeline + Kaggle GPU runner (`src/kaggle_job.py`, `src/kaggle_runner.py`) + local resumable runners (`src/local_eval.py`, `src/local_clearvoice.py`, `src/local_whisper.py`)
- [x] Completed **all 13/13 codec & reference conditions** on `dev-clean` (`n=50` pairs, 40 speakers) — froze pooled 1% FPR threshold **`τ = 0.316865`**
- [x] Completed **all 14/14 conditions** on speaker-disjoint `test-clean` (`n=50` pairs across 40 disjoint speakers; `ClearerVoice FRCRN_SE_16K` `n=4` pairs; `faster-whisper base.en` `n=15` clips/condition)
- [x] Saved 10 curated A/B demo WAV clips in `demos/` and frame-level AudioSeal timeline in `results/timeline_demo.json`
- [x] Generated statistical summary (`results/summary.json`, `results/summary_table.csv`, `results/paired_diffs.csv`, `results/threshold_calibration.json`)
- [x] Generated all 4 figures in `figures/`
- [x] Passed **6/6** unit tests (`pytest tests/test_pipeline.py`)
- [x] Built presentation slides: `deliverables/NeuralCodecLaundering_Slides.pptx` (13 slides + speaker notes + embedded playable A/B WAV demos)
- [x] Built formal PDF report: `deliverables/MoshfiqurRahmanNayeem+2023030060.pdf`
- [x] Wrote `DEFENSE.md` (15 examiner Q&As tied to repo files & real numbers)
- [x] Packaged code ZIP: `deliverables/MoshfiqurRahmanNayeem+2023030060_code.zip`
- [x] Committed and pushed clean repo to GitHub (`frogboynayeem/multimedia-technology`)

## Key Results Summary (`test-clean`, frozen dev-clean `τ = 0.3169`)
- **Reference WAV:** `AUROC=1.000`, `TPR@1%FPR=1.00`, `ctrl_fpr=0.00`, `BER=0.000`, `PESQ=4.43`, `STOI=0.998`, `WER=2.4%`
- **Opus 12 kbps (`12.29k`):** `AUROC=1.000`, `TPR@1%FPR=1.00`, `ctrl_fpr=0.00`, `BER=0.003`, `PESQ=3.81`, `STOI=0.969`, `WER=2.4%`
- **WavTokenizer 0.9 kbps:** `AUROC=0.538`, `TPR@1%FPR=0.00`, `ctrl_fpr=0.00`, `BER=0.309`, `PESQ=2.11`, `STOI=0.892`, `WER=4.3%`
- **EnCodec 1.5 kbps:** `AUROC=0.718`, `TPR@1%FPR=0.48`, **`ctrl_fpr=0.16`**, **`BER=0.543`**, `PESQ=1.58`, `STOI=0.848`, `WER=7.1%`
- **ClearerVoice FRCRN (`n=4`):** `AUROC=1.000`, `TPR@1%FPR=1.00`, `ctrl_fpr=0.00`, `BER=0.000`, `PESQ=4.37`, `STOI=0.990`

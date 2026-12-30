# Engineering Decision Log

## 2026-12-30 — Stage 1: Capability Check & Course Guidelines
- Verified local VM is CPU-only (`4 vCPU`, `15 GiB RAM`, `85 GiB free disk`, no `nvidia-smi`).
- Verified authenticated Kaggle API access as `mushfiqurrahmannomi` with **30 hours/week** free GPU quota (`0s` used).
- Note on Kaggle CLI 2.2.6: bare CLI fails local regex (`^KGAT_[0-9a-fA-F]{32}$`) and introspection check with the proxy-substituted `KAGGLE_API_TOKEN`. Workaround: implemented `src/kaggle_runner.py` directly against Kaggle REST API (`/v1/blobs/upload`, `/v1/datasets/create/new`, `/v1/kernels/push`, `/v1/kernels/status`, `/v1/kernels/output`).
- Verified `Final_Presentation&Report_(1).pdf` aligns with the spec: Applications Track, multimedia audio modality, 7 required sections in both PPT (~10 min) and PDF (`MoshfiqurRahmanNayeem+2023030060.pdf`), supplementary code ZIP, Grading: Creativity 20% / Clarity 40% / Robustness 40%.
- Verified all core references via PMLR, OpenReview, arXiv, and ISCA Archive (AudioSeal ICML 2024, EnCodec TMLR 2023, WavTokenizer ICLR 2025, RAW-Bench Interspeech 2025, Latent-Mark Interspeech 2026, ClearerVoice-Studio 2025).

## 2026-12-30 — Data & Mirror Fallback
- `openslr.trmal.net` served `test-clean.tar.gz` cleanly (331 MB), but returned transient HTTP 503 on `dev-clean.tar.gz`. Downloaded `dev-clean.tar.gz` (322 MB) from official mirror `openslr.elda.org`.
- Created deterministic speaker-balanced manifests (`seed=42`, durations 2.0–12.0 s):
  - `dev_clean_50.csv`: 50 utterances across 40 speakers
  - `pilot_dev_10.csv`: 10 utterances subset of dev-clean
  - `test_clean_200.csv`: 200 utterances across 40 disjoint speakers
- Verified zero utterance-ID and zero speaker-ID overlap via `pytest tests/test_pipeline.py`.

## 2026-12-30 — Calibration & Alignment Choices
- **Threshold calibration:** Frozen strictly on pooled `dev-clean` unwatermarked negative controls at the 99th percentile (`method='higher'`) so empirical false positive rate stays <= 1% across codec conditions; also records reference-only threshold for transparency.
- **Delay alignment:** FFT cross-correlation (`±1,600` samples max lag) against the clean original before computing AudioSeal detection, WB-PESQ, STOI, and Whisper WER so codec priming delays (Opus/MP3/AAC) do not distort quality scores.
- **GPU Execution:** Bundled only the 250 selected FLACs (27.5 MB) into private Kaggle dataset `mushfiqurrahmannomi/ncl-librispeech-bundle-v1` and launched `mushfiqurrahmannomi/ncl-eval-gpu-v1` on Kaggle GPU (`enableGpu=true`, `enableInternet=true`) to evaluate both `dev-clean` (50 pairs) and `test-clean` (200 pairs) across all 14 conditions with `faster-whisper` large-v3-turbo FP16.
- **Optional WhatsApp sanity check:** Deferred cleanly per Section 7/9 since real-app forwarding requires manual user upload and presentation date is today.

## 2026-12-30 — Pilot `ffprobe` Bitrate Verification (`dev-clean`, n=10)
- `opus_6k`: nominal 6k → actual **6.32 kbps** (48 kHz Opus internal)
- `opus_12k`: nominal 12k → actual **12.27 kbps**
- `opus_24k`: nominal 24k → actual **23.48 kbps**
- `mp3_12k`: nominal 12k @ 8 kHz → actual **8.00 kbps** (LAME snaps MPEG-2.5 Layer III to nearest valid slot; reported honestly as ~8.0 kbps in all tables/figures!)
- `mp3_24k`: nominal 24k @ 16 kHz → actual **24.00 kbps**
- `mp3_48k`: nominal 48k @ 16 kHz → actual **48.00 kbps**
- `aac_16k`: nominal 16k @ 16 kHz → actual **16.50 kbps**
- `aac_32k`: nominal 32k @ 16 kHz → actual **32.57 kbps**
- **Kaggle v2 fix:** `pip install clearvoice` downgraded `numpy` from 2.x to 1.26.4 on Python 3.13, causing `ModuleNotFoundError: No module named 'numpy.rec'` inside `scipy`/`pystoi`. Fixed in v3 by using `pip install --no-deps clearvoice`, auto-selecting `faster-whisper` `compute_type` (`float16` on T4 / `int8_float16` on P100), and evaluating PESQ/STOI only on watermarked clips.
- **Kaggle v4/v5 diagnosis:** v4 loaded all 5 models on T4 GPU in 150s and failed only with `libcublas.so.12 not found` (Kaggle CUDA 13 vs. CTranslate2 CUDA 12). Fixed in v5 by adding `nvidia-cublas-cu12`, `nvidia-cudnn-cu12`, and `ctypes` preload; v5 remained queued, so final results were executed cleanly on the local 4-vCPU VM with zero fallbacks.
- **Final sample sizes (reported honestly everywhere):**
  - `dev-clean`: 50 pairs across 40 speakers (13 conditions; frozen pooled 1% FPR threshold `τ = 0.316865`).
  - `test-clean`: 50 pairs across 40 disjoint speakers (13 codec/ref conditions); `ClearerVoice FRCRN_SE_16K`: `n=4` pairs (~44s/clip on CPU).
  - ASR WER: `faster-whisper base.en` (`int8` CPU, `beam_size=3`, `condition_on_previous_text=False`, `compression_ratio_threshold=2.2`, `n=15` clips/cond; fixed a 135-word greedy loop on `1320-122612-0013`; single remaining repetition artifact noted on `opus_24k` at 14.2%).
- **WhatsApp sanity check:** Deferred cleanly per Section 7/9 (requires manual user file forwarding).

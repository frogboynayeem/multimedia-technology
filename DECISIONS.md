# DECISIONS.md — v2 Engineering & Methodology Decisions

Every autonomous choice made during the v2 upgrade is logged here with its rationale.

## 2026-12-30 — v1 Audit & Archival
- Archived all v1 outputs untouched into `results/v1/` before starting any v2 work.
- **v1 issues identified in audit:**
  1. Single watermark (`AudioSeal`), only 2 neural codecs (`EnCodec`, `WavTokenizer`), `test-clean` `n=50` pairs (target `n=500`), `dev-clean` `n=50` pairs (target `n=500`).
  2. `ASR` ran on CPU `base.en` (`n=15` clips/cond) with one remaining loop artifact on `opus_24k` (`14.2%`).
  3. No speaker similarity metric, no multiple-comparison correction (BH-FDR), no clean-only vs. pooled vs. per-condition threshold comparison, no causal ablations (bandwidth, resampling, phase), and no automated `check_claims.py`.
  4. `v1` did NOT test **why** EnCodec triggered false-positive drift on clean controls — v2 tests causal hypotheses directly via ablations rather than asserting untested causes.

## 2026-12-30 — Model Selection (Verified Primary Sources)
- **Watermarks (3+ schemes, all public & ungated):**
  - `AudioSeal` (`facebook/audioseal`, MIT, 16 kHz, 16-bit localized detector)
  - `WavMark` (`wavmark==0.0.3`, MIT, 16 kHz, 16-bit message)
  - `SilentCipher` (`silentcipher==1.0.5` / `sony/silentcipher`, MIT, 16 kHz or 44.1 kHz)
  - `Perth` (`resemble-perth==1.0.1`, MIT, tested in smoke-test; kept if clean and fast)
  - **2026 codec-robust check:** `Latent-Mark` (`yenshan0530/Latent-Mark`, Interspeech 2026) and `NeuMark` / `NeuMark-Native` (`goannan/NeuMark-Native`, 2026) exist as research papers/repos, **but GitHub API returned 403 rate-limit/unauthenticated access on inspection and they are latent-space / TTS-native schemes tied to specific codec/TTS pipelines** (not drop-in post-hoc waveform watermarkers). Logged clearly in `RESEARCH.md` and excluded from post-hoc drop-in evaluation.
- **Neural Codecs (5+ schemes, all ungated on HF/PyPI):**
  - `EnCodec 24 kHz` (`facebook/encodec_24khz`, 1.5, 3.0, 6.0 kbps)
  - `WavTokenizer 75 tok/s` (`novateur/WavTokenizer-medium-speech-75token`, ~0.9 kbps)
  - `DAC 16 kHz` (`descript-audio-codec==1.0.0`, 6.0 kbps)
  - `SNAC 24 kHz` (`snac==1.2.1`, `hubertsiuzdak/snac_24khz`, ~0.98 kbps)
  - `Kyutai Mimi` (`kyutai/mimi`, 1.1 kbps / 12.5 Hz; via `transformers` `MimiModel` or `moshi`)
  - `BigCodec` (`Alethia/BigCodec`, ~1.04 kbps; smoke-tested, kept if clean install in <=3 attempts)
- **Traditional Codecs (`ffmpeg`, actual bitrate verified via `ffprobe`):**
  - Opus: 6, 12, 24 kbps (`libopus`, VoIP)
  - MP3: 12 kbps nominal @ 8 kHz (actual 8.0 kbps reported honestly), 24 kbps @ 16 kHz, 48 kbps @ 16 kHz (`libmp3lame`)
  - AAC: 16, 32 kbps @ 16 kHz (`aac`)
- **ASR:** `faster-whisper` `large-v3-turbo` FP16 on Kaggle T4/P100 GPU (or best verified model that runs reliably on **every** clip), with `nvidia-cublas-cu12`/`nvidia-cudnn-cu12` preload fix proven in v1.
- **Speaker Similarity:** `microsoft/wavlm-base-plus-sv` (cosine similarity of L2-normalized embeddings between clean original and processed watermarked speech).
- **Perceptual Quality:** Wideband `PESQ` (16 kHz) + `STOI`. `ViSQOL` checked in smoke-test; dropped gracefully with documented reason if Bazel/C++ build is unavailable in container.

## 2026-12-30 — Dataset Sizing & Compute Strategy
- **Calibration split (`dev-clean`):** **500** speaker-balanced utterances across 40 speakers (wait: check exact count available in `dev-clean` with 2–12 s filter!).
- **Evaluation split (`test-clean`):** **500** speaker-balanced utterances across 40 disjoint speakers.
- **Zero leakage:** Asserted in `src/data_prep.py` and `pytest`.
- **Compute strategy:** Use **Kaggle T4/P100 GPU** (28.7h remaining quota!) for heavy GPU runs, **smoke-testing on 5 clips first**, checkpointing per condition, and making every script resumable. **Important lesson from v1:** NEVER push duplicate versions while a kernel is running/queued, and ALWAYS verify `pip` doesn't downgrade `numpy<2` on Python 3.13!
- **Secondary datasets (separate test sets):**
  - Noisy speech: LibriSpeech `test-clean` mixed with **real noise** (MUSAN noise subset if fast to fetch, or small verified subset via HuggingFace) at 10 dB SNR — never cut clean controls.
  - Mandarin speech: **AISHELL-1** test subset (small verified subset downloaded cleanly without pulling a 15 GB archive into our VM disk).
- **Causal ablations (pre-registered in `PLAN.md`):**
  1. **Resampling ablation:** `16k -> 24k -> 16k` and `16k -> 8k -> 16k` (no codec!) to isolate sample-rate conversion from quantization.
  2. **Bandwidth ablation:** Low-pass FIR filter at 4 kHz, 6 kHz, and 7 kHz (zero-phase `sosfiltfilt`) to isolate frequency truncation.
  3. **Phase-scrambling ablation:** Preserve STFT magnitude, randomize phase (and Griffin-Lim reconstruction) to isolate waveform phase loss from spectral loss.
  4. **Bitrate / quantizer-depth ablation:** Sweep EnCodec RVQ bandwidths (`1.5, 3.0, 6.0, 12.0 kbps`) and Opus bitrates (`6, 12, 24 kbps`) while tracking both watermark TPR and negative-control drift.
- **ASR Repetition-Loop Rule (fixed in advance):** Flag any hypothesis where `len(hyp_words) > 2.0 * len(ref_words) + 5` OR any 4-gram repeats ≥ 3 times. Always report **BOTH** raw corpus WER and loop-excluded corpus WER (plus the exact flagged clip count per condition).

## 2026-12-30 — Threshold Calibration Policy
- Calibrate each watermark detector **separately** on `dev-clean` (`n=500`) ONLY for target `FPR = 1%`.
- Report all three threshold policies side-by-side:
  1. **Pooled** (99th percentile of unwatermarked controls across *all* conditions on `dev-clean`).
  2. **Clean-only** (99th percentile of uncompressed `ref_wav` unwatermarked controls on `dev-clean`).
  3. **Per-condition** (99th percentile of unwatermarked controls under the *same* codec condition on `dev-clean` — oracle channel-aware detector).
- Always report **measured test FPR right beside every test TPR**.

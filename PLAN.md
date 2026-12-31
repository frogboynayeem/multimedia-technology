# PLAN.md — Pre-Registered Experimental Protocol (Written Before Running v2 Test Set)

**Project:** Neural Codec Laundering: Can Ultra-Low-Bitrate AI Speech Codecs Erase Provenance Watermarks While Preserving Speech?  
**Author:** Moshfiqur Rahman Nayeem (`2023030060`)  
**Frozen date:** 2026-12-30 (prior to v2 `test-clean` execution)

## 1. Research Questions
- **RQ1 (Cross-Watermark Survival):** Do modern neural speech codecs (`EnCodec`, `WavTokenizer`, `DAC`, `SNAC`, `Mimi`, optionally `BigCodec`) erase post-hoc speech watermarks (`AudioSeal`, `WavMark`, `SilentCipher`, optionally `Perth`) where traditional codecs (`Opus`, `MP3`, `AAC`) preserve them?
- **RQ2 (Utility & Identity Preservation):** When a watermark is erased ("laundered"), how much perceptual quality (`WB-PESQ`, `STOI`), speaker identity (`WavLM-SV` cosine similarity), and downstream ASR utility (`Whisper large-v3-turbo WER`) remain?
- **RQ3 (Calibration Sensitivity & Negative-Control Drift):** How severely do unwatermarked negative controls drift under each codec × detector pair, and how do **pooled**, **clean-only**, and **per-condition** 1% FPR thresholds change conclusions?
- **RQ4 (Causal Mechanisms):** Which signal transformation(s) explain watermark erasure and false-positive drift — **resampling**, **bandwidth truncation**, **phase loss**, or **low-bitrate quantization**?
- **RQ5 (Generalization Beyond Clean English):** Do survival/laundering patterns hold on **noisy speech** (additive real noise, 10 dB SNR) and **Mandarin speech** (AISHELL-1 test subset), quota permitting?

## 2. Pre-Registered Hypotheses
- **H1:** At bitrates ≤ 1.5 kbps, single-codebook/ultra-low-bitrate neural codecs (`WavTokenizer 0.9k`, `SNAC 0.98k`, `Mimi 1.1k`) reduce `TPR @ 1% FPR` significantly below `Opus 12 kbps` for all waveform watermarks (BH-FDR adjusted `p < 0.05` on paired speaker-level bootstrap).
- **H2:** Despite watermark erasure (`TPR < 0.20`), ultra-low-bitrate neural codecs preserve intelligible speech (`STOI ≥ 0.85`, `WER` within +5 percentage points of `ref_wav`).
- **H3:** Negative-control false-positive drift is **detector-codec specific** (in v1, `EnCodec` raised `AudioSeal` clean probabilities from `0.0006` to `0.10–0.15`), causing a sharp gap between clean-only vs. pooled vs. per-condition thresholds.
- **H4:** **Phase scrambling** causes larger watermark erasure than **resampling** (`16k → 24k → 16k`) or **mild low-pass filtering** (`7 kHz`), isolating generative phase resynthesis as a primary failure mechanism.
- **H5:** Additive noise (10 dB SNR) compounds watermark degradation more strongly at low bitrates than clean speech.

## 3. Data & Splits
- **Primary English Clean:**
  - Calibration (`dev-clean`): **500** speaker-balanced utterances (40 speakers, 2.0–12.0 s, `seed=42`).
  - Test (`test-clean`): **500** speaker-balanced utterances (40 **disjoint** speakers, 2.0–12.0 s, `seed=44`).
  - **Every** watermarked utterance has a matched unwatermarked **clean negative control** under **every** condition.
- **Secondary Test Sets (quota permitting, cut in order: Mandarin → noisy → extra codecs; NEVER cut controls):**
  - Noisy speech: 100 speaker-balanced `test-clean` pairs with additive noise at 10 dB SNR.
  - Mandarin speech: 100 `AISHELL-1` test pairs (if compact subset downloads cleanly).

## 4. Fixed Calibration & Threshold Policies
For each watermark detector **separately**, on `dev-clean` (`n=500` unwatermarked controls per condition) with target `FPR = 0.01`:
1. **Pooled threshold (`τ_pooled`):** 99th percentile (`method='higher'`) over all unwatermarked `dev-clean` scores pooled across all conditions.
2. **Clean-only threshold (`τ_clean`):** 99th percentile over uncompressed `ref_wav` unwatermarked `dev-clean` scores.
3. **Per-condition threshold (`τ_cond`):** 99th percentile over unwatermarked `dev-clean` scores under the *same* condition (oracle channel-aware bound).

**Rule:** Always report **measured test FPR right beside every test TPR** for each threshold policy.

## 5. Metrics & Statistical Protocol
- **Provenance:** `AUROC`, `TPR @ 1% FPR` + measured `test FPR` (under all 3 thresholds), mean score (pos & neg), **payload BER** (for multi-bit schemes: AudioSeal 16-bit, WavMark 16-bit, SilentCipher payload).
- **Perceptual Quality:** Wideband `PESQ` (16 kHz) & `STOI` against clean original after FFT cross-correlation lag alignment (`±1,600` samples). `ViSQOL` if installable without breaking Python deps.
- **Speaker Identity:** `WavLM-base-plus-sv` cosine similarity between clean original and processed watermarked speech.
- **Downstream ASR Utility:** `faster-whisper large-v3-turbo` (`language='en'`, `beam_size=3`, `temperature=0.0`, `condition_on_previous_text=False`, `compression_ratio_threshold=2.2`) on **every** clip (watermarked & control if GPU runtime permits; documented honestly otherwise).
- **Fixed ASR Repetition-Loop Rule:** Flag any clip where `len(hyp_words) > 2.0 * len(ref_words) + 5` OR any 4-gram appears `>= 3` times. Report **both** raw corpus WER and loop-excluded corpus WER, plus the count of flagged clips per condition.
- **Uncertainty & Multiple Comparisons:** 95% **speaker-level cluster bootstrap CIs** (`2,000` resamples, `seed=1337`). Paired speaker-level bootstrap differences (each neural codec vs. `opus_12k`) with **Benjamini–Hochberg FDR** correction (`α = 0.05`) across all hypothesis tests.

## 6. Pre-Registered Causal Ablations (Subset: 100 speaker-balanced `test-clean` pairs)
1. **Resampling only (no codec):** `16k → 24k → 16k`, `16k → 8k → 16k`.
2. **Bandwidth truncation only (zero-phase Butterworth SOS):** low-pass at `4 kHz`, `6 kHz`, `7 kHz`.
3. **Phase loss only:** STFT magnitude preserved + random phase (`istft`), and Griffin-Lim (32 iters) reconstruction.
4. **Bitrate / RVQ depth sweep:** `EnCodec` (`1.5, 3.0, 6.0, 12.0 kbps`) and `Opus` (`6, 12, 24 kbps`).

## 7. Honesty & Automation Gates
- Automated `src/check_claims.py` verifies every number cited in `README.md`, report, and slides matches `results/` exactly.
- `pytest` unit tests cover normalization, delay alignment, seeding, dev/test disjointness, BH-FDR math, loop detector, and clean watermark sanity checks.
- All v1 results remain preserved untouched in `results/v1/`.

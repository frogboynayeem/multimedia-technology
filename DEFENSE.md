# DEFENSE.md — Viva Preparation & One-Page Study Sheet

**Project:** Neural Codec Laundering: Can Ultra-Low-Bitrate AI Speech Codecs Erase Provenance Watermarks While Preserving Speech?
**Author:** Moshfiqur Rahman Nayeem (`2023030060`) · Applications Track · December 30, 2026

> Every number below comes strictly from saved outputs in `results/v2/` (`summary_v2.csv`, `paired_diffs_v2.csv`, `calibration_v2.json`, `local_ablations.csv`, `run_meta_v2.json`).

---

## One-Page Study Sheet

### What we built
- **Goal:** Measure whether modern ultra-low-bitrate neural speech codecs accidentally erase proactive AI speech watermarks while keeping speech clean, intelligible, and recognizable.
- **Scale:** 36,800 merged evaluation rows on **LibriSpeech** (`dev-clean`: 500 utterances, 40 speakers, seed 42; `test-clean`: 500 utterances, 40 **disjoint** speakers, seed 44). Zero model training (Applications Track).
- **Watermarks tested:**
  1. **AudioSeal** (Meta, ICML 2024): **16/16 conditions** × 500 `dev-clean` + 500 `test-clean` pairs (`32,000` rows).
  2. **PerthNet** (Resemble AI, 2026): **10/10 conditions** × 100 `dev-clean` + 100 `test-clean` pairs (`4,000` rows).
  3. **WavMark** (2023): **4/10 `dev-clean` conditions** completed before 60-min Kaggle cap (`800` rows; reported as supplementary check only).
  - *Dropped cleanly in smoke test:* `SilentCipher` (`AssertionError`), `DAC` (`No module named 'ffmpy'`), `ViSQOL` (no Bazel build).
- **Codecs tested (16 total for AudioSeal):**
  - Reference: `ref_wav` (256 kbps, 16 kHz).
  - Traditional (`ffmpeg`, `ffprobe`-verified): Opus (`6.33`, `12.26`, `23.86` kbps), MP3 (`8.00` actual @ 8 kHz for nominal `12k`, `24.00`, `48.00` kbps), AAC (`16.53`, `32.61` kbps).
  - Neural: EnCodec (`1.5`, `3.0`, `6.0`, `12.0` kbps), WavTokenizer (`0.90` kbps), SNAC (`0.98` kbps), Kyutai Mimi (`1.10` kbps).
- **Downstream & Quality Metrics:** `Whisper large-v3-turbo` FP16 (beam 3, temp 0, `condition_on_previous_text=False`, `0` repetition loops flagged), `WavLM-SV` (`microsoft/wavlm-base-plus-sv`), WB-PESQ, STOI.
- **Frozen AudioSeal Thresholds (from `dev-clean` only, target FPR = 1%):**
  - Pooled `τ_audioseal = 0.3646` (from `8,000` negative controls).
  - Clean-only `τ = 0.0301` (from `500` uncompressed controls).
  - Per-condition range: `0.0111` (`wavtok_0.9k`) to `0.5801` (`encodec_1.5k`).

### Headline Numbers (`test-clean`, pooled `τ_audioseal = 0.3646`)
| Condition | Actual kbps | AudioSeal AUROC | AudioSeal TPR (FPR) | BER | PESQ | STOI | WER | SpkSim | Perth TPR (FPR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref_wav` | 256.0 | 1.0000 | 1.000 (0.000) | 0.000 | 4.43 | 0.998 | 2.5% | 0.999 | 1.000 (0.000) |
| `opus_24k` | 23.9 | 1.0000 | 1.000 (0.000) | 0.000 | 4.35 | 0.991 | 2.7% | 0.997 | 1.000 (0.000) |
| `opus_12k` | 12.3 | 1.0000 | 0.992 (0.000) | 0.003 | 3.85 | 0.969 | 2.7% | 0.991 | 0.980 (0.000) |
| `opus_6k` | 6.3 | 0.6364 | 0.006 (0.000) | 0.228 | 2.21 | 0.905 | 3.2% | 0.950 | 0.000 (0.000) |
| `mp3_12k` (8k*) | 8.0 | 0.9986 | 0.560 (0.000) | 0.035 | 1.51 | 0.875 | 4.4% | 0.937 | 1.000 (0.140) |
| `aac_16k` | 16.5 | 1.0000 | 1.000 (0.000) | 0.000 | 2.26 | 0.961 | 3.0% | 0.972 | — |
| `encodec_12.0k` | 12.0 | 0.9984 | 0.990 (0.024) | 0.118 | 3.39 | 0.962 | 2.7% | 0.987 | — |
| `encodec_6.0k` | 6.0 | 0.9182 | 0.666 (0.050) | 0.363 | 2.79 | 0.938 | 2.8% | 0.979 | 0.010 (0.000) |
| `encodec_1.5k` | 1.5 | 0.7067 | 0.298 (0.076) | 0.543 | 1.58 | 0.846 | 5.5% | 0.933 | 0.000 (0.000) |
| `mimi_1.1k` | 1.1 | 0.4478 | 0.000 (0.002) | 0.334 | 2.25 | 0.905 | 3.6% | 0.966 | 0.000 (0.000) |
| `snac_0.98k` | 0.98 | 0.4781 | 0.000 (0.000) | 0.302 | 2.08 | 0.892 | 4.4% | 0.954 | 0.000 (0.000) |
| `wavtok_0.9k` | 0.90 | 0.5124 | 0.000 (0.000) | 0.304 | 2.15 | 0.895 | 6.5% | 0.954 | 0.000 (0.000) |

### Core Causal Ablation (`local_ablations.csv`, AudioSeal, `n=50` pairs)
- Resampling (`16→24→16k`, `16→8→16k`) & low-pass (`7 / 6 / 4 kHz`): **mean prob = 1.000, BER = 0.000**.
- **Griffin-Lim phase reconstruction (32 iters, original magnitude as target):** sharply weakens AudioSeal — **mean prob = 0.053, BER = 0.320, PESQ = 3.63, STOI = 0.933** (`TPR = 0.020` [1/50 = 2%, `FPR = 0.000`] at pooled `τ = 0.3646`; `TPR = 0.360` [18/50 = 36%, `FPR = 0.020`] at clean-only `τ = 0.0301`).
- Random STFT phase: **mean prob = 0.001, BER = 0.271, PESQ = 1.47**.
- 1/f pink noise: `10 dB` → prob `0.263`, BER `0.079`; `0 dB` → prob `0.058`, BER `0.212`.

---

## 20 Likely Examiner Questions (Simple English Answers)

1. **What is the main question of your project?**
   We ask whether normal ultra-low-bitrate AI speech codecs (like WavTokenizer, SNAC, Mimi, EnCodec) accidentally erase AI voice watermarks while keeping the speech clear and usable.
2. **Why is this called "laundering" instead of an attack?**
   Because nobody writes a hostile attack algorithm. Simply saving or sending audio through a standard modern codec erases the watermark as a side effect.
3. **Why did you not train a new model?**
   This project is under the **Applications Track** (measurement study). Evaluating deployed pretrained models directly answers a real-world provenance safety question with zero risk of overfitting our own detector.
4. **What is your single biggest empirical finding?**
   `WavTokenizer` (0.9 kbps), `SNAC` (0.98 kbps), and `Mimi` (1.1 kbps) drop both AudioSeal and Perth detection to **0.000 TPR** (chance AUROC ~0.45–0.51), while speech remains intelligible (STOI 0.89–0.91), speaker-preserving (WavLM-SV 0.95–0.97), and easy for Whisper to transcribe (WER 3.6–6.5%).
5. **Do traditional codecs also erase watermarks?**
   At normal speech bitrates (`opus_12k`, `opus_24k`, `aac_16k`, `aac_32k`, `mp3_24k`, `mp3_48k`), AudioSeal achieves **0.992–1.000 TPR**. Only very aggressive `opus_6k` (6.33 kbps) erases AudioSeal (`0.006 TPR`) and Perth (`0.000 TPR`).
6. **Wait—why did `mp3_12k` drop to 0.560 TPR under the pooled threshold?**
   Great catch! Two reasons: first, LAME actually encoded it at **8.00 kbps @ 8 kHz** (not 12 kbps, verified by `ffprobe`). Second, its AUROC is still **0.9986**! The only reason pooled TPR fell to 0.560 is that EnCodec dragged the pooled threshold up to `0.3646`. Under per-condition calibration, `mp3_12k` recovers **0.994 TPR (FPR 0.014)**.
7. **Why are unwatermarked negative controls so important?**
   Because raw detection probability can fool you! On **AudioSeal**, passing *clean unwatermarked speech* through `encodec_1.5k` raises its false-positive rate to **0.896 (89.6%)** under a clean-only threshold (`τ = 0.0301`). Without negative controls, you would falsely claim EnCodec preserved the watermark!
8. **Did EnCodec cause the same false-positive drift on Perth?**
   No! On **Perth**, EnCodec had **0.000** false positives, whereas **`mp3_12k` (8 kHz)** jumped to **0.140 FPR** on clean speech. That proves negative-control drift is **detector × codec specific**.
9. **How did you prevent data leakage between calibration and testing?**
   We calibrated all thresholds strictly on LibriSpeech `dev-clean` (40 speakers, 500 utterances, seed 42) and tested on `test-clean` (40 completely **disjoint** speakers, 500 utterances, seed 44). A `pytest` unit test enforces zero speaker and utterance overlap.
10. **What are the three threshold policies you compared?**
    (1) **Pooled:** 99th percentile across all `dev-clean` negative controls. (2) **Clean-only:** 99th percentile across uncompressed `ref_wav` controls only. (3) **Per-condition:** oracle 99th percentile per codec. Reporting all three shows how calibration choices change conclusions.
11. **Why do you use speaker-level bootstrap CIs and Benjamini–Hochberg FDR?**
    Multiple clips from the same speaker are correlated, so utterance-level CIs would be too narrow. Resampling by **speaker** accounts for that correlation, and **BH-FDR** controls false discoveries across all 22 paired comparisons against `opus_12k` (`q_fdr = 0.0016` for neural codecs vs `opus_12k`).
12. **What *caused* AudioSeal to fail—resampling, bandwidth loss, or phase loss?**
    Our isolated ablations (`local_ablations.csv`, `n=50` pairs) point to **phase regeneration**, not resampling or bandwidth. Resampling (`16→8→16k`) and 4 kHz low-pass filtering keep AudioSeal at **1.000 / BER 0.000**, whereas Griffin-Lim reconstruction (original magnitude as target, phase re-estimated) **sharply weakens** AudioSeal—dropping mean detection probability to **0.053 (BER 0.320)** at high quality (**PESQ 3.63, STOI 0.933**), with detection rate falling to **2% (`1/50`, `FPR = 0.000`)** at the pooled threshold (`τ = 0.3646`) or **36% (`18/50`, `FPR = 0.020`)** at the clean-only threshold (`τ = 0.0301`). Griffin-Lim output only approximates the target magnitude, so this points to phase as the main factor but does not fully isolate it.
13. **What about `WavMark`? Why is it only in `dev-clean`?**
    `WavMark`'s sliding-window decoder took ~38 minutes for 5 conditions on a T4 GPU, hitting Kaggle's 60-minute cap after 4 `dev-clean` conditions (`ref_wav` `1.000`, `opus_24k` `1.000`, `opus_12k` `0.248`, `opus_6k` `0.000`; `neg=0.000`). Even there, `WavMark` was *more* fragile than AudioSeal and Perth on `opus_12k`. We report it honestly as supplementary rather than inventing missing rows.
14. **Why were `SilentCipher`, `DAC`, and `ViSQOL` not in the final tables?**
    `SilentCipher` hit an `AssertionError` and `DAC` failed on missing `ffmpy` during the Kaggle smoke test; `ViSQOL` requires a Bazel C++ build not available in the environment. Following our pre-registered rules, we dropped them cleanly and documented why in `run_meta_v2.json` and `DECISIONS.md`.
15. **Did Whisper suffer from repetition loops like in v1?**
    No. In v1, greedy `base.en` looped on one clip (`1320-122612-0013`). In v2, we upgraded to **`Whisper large-v3-turbo` FP16** with `beam_size=3`, `condition_on_previous_text=False`, and `compression_ratio_threshold=2.2`, plus a pre-registered `flag_asr_loop` rule: **0 loops** were flagged across all 8,000 watermarked `test-clean` clips.
16. **How did you ensure codecs were actually time-aligned before computing PESQ/STOI?**
    Codecs introduce priming delay (e.g., Opus lookahead, MP3 frame padding). Before scoring, we estimate lag via FFT cross-correlation over up to ±1,600 samples (±100 ms) and trim signals to match. A unit test verifies exact lag recovery.
17. **What are your main limitations?**
    Clean English read speech only (LibriSpeech); Mandarin (`AISHELL-1`, 14.9 GB) and `MUSAN` (10.5 GB) were deferred due to disk/session budgets (1/f pink noise at 10/0 dB was run instead). We tested post-hoc waveform watermarks, not 2026 codec-latent watermarks like `Latent-Mark` or `NeuMark`. We used simulated codecs rather than live WhatsApp/WeChat recordings.
18. **How could future systems resist neural codec laundering?**
    Recent 2026 research (`Latent-Mark`, Interspeech 2026; `NeuMark-Native`, 2026) proposes embedding provenance signals directly inside the codec's latent/quantized token space rather than fragile waveform phase.
19. **How do we know your numbers match your report and slides?**
    Every table, chart, PDF page, and slide pulls directly from `results/v2/` via Python scripts—zero hand-typed numbers. `python3 -m src.check_claims` automatically verifies ranges, negative controls, stale phrases, and frozen thresholds, and `pytest` checks data disjointness, lag alignment, loop detection, and BH-FDR.
20. **What role did AI tools play in this project?**
    An AI coding assistant helped write pipeline scripts, plotting/report generation code, and layout checks. All experiments were executed on real data with real pretrained weights; every number and citation comes strictly from verified outputs in `results/v2/` and primary sources in `RESEARCH.md`.

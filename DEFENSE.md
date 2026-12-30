# Defense Q&A — Neural Codec Laundering

**Author:** Moshfiqur Rahman Nayeem (`2023030060`)  
**Course:** Multimedia Technology (December 30, 2026)  
**Grounded strictly in:** `results/summary_table.csv`, `results/threshold_calibration.json`, `results/paired_diffs.csv`, `results/scores_dev.csv`, `results/scores_test.csv`, `LOG.md`, and `src/`.

---

### Q1. Why do you need unwatermarked negative controls under every codec condition instead of just reporting raw AudioSeal detection probability?
Because neural codecs can trigger **severe false-positive drift** on completely unwatermarked speech. In `results/scores_dev.csv` (n=650 negative controls), traditional codecs and WavTokenizer kept mean clean probability between `0.0002` and `0.0008` (max `0.0187`), whereas **EnCodec** pushed unwatermarked mean probability to `0.1471` (1.5 kbps, max `0.6064`), `0.1238` (3.0 kbps), and `0.1023` (6.0 kbps). Without negative controls, a naive researcher would mistake EnCodec's SEANet-style reconstruction artifacts for watermark survival. See `src/analysis.py` (`calibrate_threshold`) and `results/summary_table.csv`.

### Q2. Why is your frozen 1% FPR threshold `τ = 0.3169` so much higher than `0.0070`?
`τ = 0.316865` is the 99th percentile (`method='higher'`) of the **pooled** `dev-clean` unwatermarked negative controls across all 13 evaluated conditions (saved in `results/threshold_calibration.json`). The `ref_wav`-only 99th percentile is only `0.0070`, so EnCodec's negative-control tail elevates the pooled threshold by ~**45×** in order to guarantee ≤1% FPR across realistic unknown channels. We froze `τ` strictly on `dev-clean` and never retuned it on `test-clean`.

### Q3. Did EnCodec actually preserve AudioSeal, or did it launder it?
It **laundered** the watermark at 1.5–3.0 kbps while fooling raw probability detectors. In `results/summary_table.csv`, `encodec_1.5k` shows `AUROC = 0.7184` and `TPR @ 1% FPR = 0.48`, yet its **unwatermarked FPR jumps to `0.16` (16× the target 1%!)** and its **16-bit payload BER is `0.5425`** — literally indistinguishable from random coin-flipping (0.50). Similarly, `encodec_3.0k` has `BER = 0.5038` and `ctrl_fpr = 0.12`. Only at 6.0 kbps does BER begin to drop below chance (`0.3513`).

### Q4. Why is `WavTokenizer 0.9 kbps` the sharpest "laundering" case in your data?
`wavtok_0.9k` (75 tokens/s, single codebook, `novateur/WavTokenizer-medium-speech-75token`) reduces AudioSeal `TPR @ 1% FPR` from `1.00` to **`0.00`**, `AUROC` to **`0.5380`** (near random), and `ctrl_fpr` to `0.00` — completely erasing detection — **while keeping Whisper WER at `4.3%`** (vs. `2.4%` for Original WAV) and `STOI = 0.892` (`PESQ = 2.11`). That is higher perceptual quality and intelligibility than `MP3 8.0 kbps` (`PESQ = 1.50`, `STOI = 0.873`, `WER = 9.8%`) at roughly **one-ninth the bitrate**.

### Q5. How does `Opus 6 kbps` compare to `WavTokenizer 0.9 kbps`?
Both collapse `TPR @ 1% FPR` to `0.00` at `τ = 0.3169`, but they behave differently under the hood (`results/summary_table.csv`):
- `opus_6k` (actual `6.33 kbps`) retains partial payload structure (`BER = 0.2387`, `AUROC = 0.6122`), with `PESQ = 2.17`, `STOI = 0.903`, `WER = 6.7%`.
- `wavtok_0.9k` (`0.90 kbps` — **7× lower bitrate**) pushes `AUROC` further down to `0.5380`, worsens `BER` to `0.3088`, and still achieves **lower Whisper WER (`4.3%`)**.

### Q6. Why did you label `mp3_12k` as `8.00 kbps` in your table and plots?
Per Section 4 of our protocol, we verified every traditional codec file with `ffprobe` (`src/codecs.py`, `src/utils.py:ffprobe_info`). Because MPEG-2.5 Layer III at `8000 Hz` does not have a valid 12 kbps frame slot in LAME (`libmp3lame`), ffmpeg snapped it to **`8.00 kbps`**. Rather than mislabeling the condition as 12 kbps, we plot and tabulate every traditional codec at its **actual `ffprobe`-delivered bitrate** (`LOG.md`).

### Q7. How do you know `dev-clean` and `test-clean` have zero leakage?
`src/data_prep.py` performs speaker-balanced round-robin selection (`seed=42`) independently on LibriSpeech `dev-clean` (40 speakers) and `test-clean` (40 different speakers) and explicitly asserts both utterance-ID and speaker-ID disjointness. `tests/test_pipeline.py::test_no_dev_test_overlap` re-verifies this on every `pytest` run (`6 passed`).

### Q8. How did you handle codec priming delays before computing PESQ and STOI?
`src/utils.py:align_signals` computes FFT cross-correlation between each degraded waveform and the clean original (`±1,600` samples max lag) to align start samples before calling `pesq` (wideband 16 kHz) and `pystoi`. This is unit-tested on both positive (`+312` samples) and negative (`-128` samples) synthetic shifts in `tests/test_pipeline.py` (correlation `> 0.9999`).

### Q9. Why does `opus_24k` show `WER = 14.2%` when `opus_12k` is `2.4%` and `ref_wav` is `2.4%`?
We inspected raw transcripts rather than hiding the anomaly. Even after adding `beam_size=3`, `condition_on_previous_text=False`, and `compression_ratio_threshold=2.2` in `src/local_whisper.py` (which fixed a severe 135-word loop on clip `1320-122612-0013` in `ref_wav`/`opus_12k`/`mp3_24k`), one repetition remained on `opus_24k` inside our `n=15` CPU Whisper subset. We report the exact measured number honestly and note it as a small-`n` ASR decoding artifact (`LOG.md`).

### Q10. Why didn't ClearerVoice-Studio (`FRCRN_SE_16K`) erase AudioSeal?
On **clean studio LibriSpeech** (`n=4` pairs, `src/local_clearvoice.py`), `FRCRN_SE_16K` preserved AudioSeal almost completely (`AUROC = 1.000`, `TPR = 1.00`, `BER = 0.000`, `PESQ = 4.37`, `STOI = 0.990`). Because the input speech has virtually no background noise, the denoiser applies minimal spectral suppression and leaves the embedded watermark intact. On noisy real-world speech (or cascaded with codecs), an enhancer might behave much more aggressively.

### Q11. Why did you compute 95% **speaker-level** cluster bootstrap CIs instead of utterance-level CIs?
Utterances from the same speaker share vocal tract acoustics and recording conditions, so treating them as independent underestimates variance. `src/analysis.py:speaker_bootstrap_ci` resamples **speakers** with replacement (`2,000` iterations, `seed=1337`).

### Q12. Why did you run local CPU evaluation instead of Kaggle GPU?
We built and pushed a full Kaggle GPU pipeline (`src/kaggle_job.py`, `src/kaggle_runner.py`, private dataset `mushfiqurrahmannomi/ncl-librispeech-bundle-v1`). After fixing two container issues (`clearvoice` downgrading `numpy` on Python 3.13, and `libcublas.so.12` missing for CTranslate2 in Kaggle's CUDA 13 image), v5 remained stuck in Kaggle's T4 queue past our presentation deadline. Rather than inventing or waiting indefinitely, we executed all 14 real conditions locally with zero fallbacks (`AudioSeal`, `EnCodec`, `WavTokenizer`, `ClearerVoice FRCRN_SE_16K`, `ffmpeg`, `faster-whisper`) and explicitly documented exact sample sizes (`n=50` dev/test pairs, `ClearerVoice n=4`, `Whisper base.en n=15`).

### Q13. How does your work relate to `RAW-Bench` (Interspeech 2025) and `Latent-Mark` (Interspeech 2026)?
- `RAW-Bench` (Özer et al., Interspeech 2025) benchmarked audio watermarks broadly and identified neural codecs as a top threat.
- `Latent-Mark` (Chen et al., Interspeech 2026) trains a new codec-latent watermarking architecture to survive neural compression.
- Our Applications Track project is a **zero-training measurement study** focused specifically on Meta's widely deployed **AudioSeal** 16 kHz across the full **Rate–Utility–Provenance triangle** — and uniquely quantifies EnCodec's **negative-control false-positive drift** alongside `WavTokenizer 0.9 kbps`.

### Q14. What are the three biggest limitations of your study?
1. **Single domain:** English read speech (LibriSpeech clean); noisy, accented, conversational, and multilingual speech are untested.
2. **Single watermark & ASR:** Only Meta AudioSeal 16 kHz and `faster-whisper base.en` (`n=15` CPU subset; `large-v3-turbo FP16` script ready in `src/kaggle_job.py`).
3. **Sample size & simulated channels:** `n=50` speaker-disjoint `test-clean` pairs (`ClearerVoice n=4` due to ~44s/clip CPU runtime), and simulated codec passes rather than live WhatsApp/WeChat transmission.

### Q15. How do I reproduce your exact tables, figures, slides, and PDF report from scratch?
See `README.md` and `Makefile`:
1. `make data` — regenerates speaker-balanced disjoint manifests from LibriSpeech (`dev-clean` & `test-clean`).
2. `python3 -m src.local_eval --split dev` & `--split test --test-manifest test_clean_50.csv --skip-clearvoice` — runs AudioSeal + codecs + EnCodec + WavTokenizer + PESQ + STOI.
3. `python3 -m src.local_clearvoice --n-pairs 4` & `python3 -m src.local_whisper --model base.en --n-clips 15` — adds ClearerVoice and Whisper WER.
4. `make run_eval && make figures && make slides && make report && make zip && make test` — regenerates every saved table, figure, PPTX, PDF, code ZIP, and verifies all 6 pytest checks.

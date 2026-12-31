# RESEARCH.md — Verified Primary-Source Survey (as of Dec 30, 2026)

Every paper, repository, weight release, commit/SHA, and license below was checked directly via HuggingFace API, PyPI JSON API, GitHub API, PMLR, OpenReview, arXiv, or ISCA Archive.

## 1. Speech Watermarking Schemes

| Scheme | Primary Paper | Code / Weights | Revision / Ver | License | Sample Rate / Payload | Status for v2 |
|---|---|---|---|---|---|---|
| **AudioSeal** | San Roman et al., *Proactive Detection of Voice Cloning with Localized Watermarking*, ICML 2024 (PMLR 235; arXiv:2401.17264) | HF `facebook/audioseal` (ungated), PyPI `audioseal` | HF sha `3c19eba533` | MIT | 16 kHz, 16-bit localized | **SELECTED** (post-hoc waveform) |
| **WavMark** | Chen et al., *WavMark: Watermarking for Audio Generation*, arXiv:2308.12770 (2023) | GH `wavmark/wavmark`, PyPI `wavmark` | PyPI `0.0.3` | MIT | 16 kHz, 16-bit (32-bit block) | **SELECTED** (post-hoc waveform) |
| **SilentCipher** | Singh et al., *SilentCipher: Deep Audio Watermarking*, Sony AI (2024) | HF `sony/silentcipher` (ungated), PyPI `silentcipher` | HF sha `a1c4d02190`, PyPI `1.0.5` | See HF/repo | 16 kHz / 44.1 kHz, 40-bit | **SELECTED** (post-hoc waveform) |
| **Perth** | Resemble AI, *Open Audio Watermarking Tool* (GH `resemble-ai/Perth`, pushed `2026-09-02`) | PyPI `resemble-perth` | PyPI `1.0.1` | MIT | 32 kHz / implicit detector | **CANDIDATE** (smoke-test) |
| **Latent-Mark** | Chen et al., *Latent-Mark: An Audio Watermark Robust to Neural Codec Compression*, Interspeech 2026 Long Track, pp. 3052–3061 (arXiv:2603.05310) | GH `yenshan0530/Latent-Mark` (pushed `2026-10-29`) | — | MIT | Codec-latent watermarking | **CITED** (latent-space; not drop-in waveform) |
| **NeuMark / NeuMark-Native** | Toda et al. (2026), arXiv:2609.25719 & arXiv:2610.05215 | GH `goannan/NeuMark`, `goannan/NeuMark-Native` (pushed `2026-10-10`) | `NeuMark-Native.pt` (80.5 MB) | Unspecified (`null` on GH) | Discrete RVQ-latent / VALL-E native | **CITED** (TTS/codec-native; not drop-in post-hoc) |
| **DeltaMark** | No matching GitHub repo with public weights returned in search | — | — | — | — | **EXCLUDED** (no public weights found) |

## 2. Neural Audio Codecs

| Codec | Primary Paper | Code / Weights | Revision / Ver | License | Bitrate / SR | Status for v2 |
|---|---|---|---|---|---|---|
| **EnCodec** | Défossez et al., *High Fidelity Neural Audio Compression*, TMLR 2023 (OpenReview `ivCd8z8zR2`) | HF `facebook/encodec_24khz` (ungated), PyPI `encodec` | HF sha `c1dbe2ae` | MIT | 1.5, 3.0, 6.0, 12.0 kbps @ 24 kHz | **SELECTED** |
| **WavTokenizer** | Ji et al., *WavTokenizer: an Efficient Acoustic Discrete Codec Tokenizer for Audio Language Modeling*, ICLR 2025 (OpenReview `yBlVlS2Fd9`) | GH `jishengpeng/WavTokenizer`, HF `novateur/WavTokenizer-medium-speech-75token` | HF sha `8858552e` | MIT | ~0.9 kbps (75 tok/s) @ 24 kHz | **SELECTED** |
| **DAC** | Kumar et al., *High-Fidelity Audio Compression with Improved RVQGAN*, NeurIPS 2023 | PyPI `descript-audio-codec` | PyPI `1.0.0` | MIT | ~6.0 kbps @ 16 kHz | **SELECTED** |
| **SNAC** | Siuzdak et al., *SNAC: Multi-Scale Neural Audio Codec* (2024) | PyPI `snac`, HF `hubertsiuzdak/snac_24khz` | PyPI `1.2.1`, HF sha `d73ad176` | MIT | ~0.98 kbps @ 24 kHz | **SELECTED** |
| **Kyutai Mimi** | Défossez et al., *Moshi: a speech-text foundation model for real-time dialogue* (2024) | HF `kyutai/mimi` (ungated; `transformers` `MimiModel`) | HF sha `89091b3e46` | CC BY 4.0 | 1.1 kbps (12.5 Hz) @ 24 kHz | **SELECTED** |
| **BigCodec** | Xin et al., *BigCodec: Pushing the Limits of Low-Bitrate Neural Speech Codec* (2024) | HF `Alethia/BigCodec` (ungated) | HF sha `c6548832ed` | CC BY-SA 4.0 | ~1.04 kbps @ 16 kHz | **CANDIDATE** (smoke-test) |

## 3. Traditional Codecs (`ffmpeg 6.1.1`)
- **Opus** (`libopus`, VoIP mode): 6, 12, 24 kbps (actual delivered bitrate & sample rate measured by `ffprobe`).
- **MP3** (`libmp3lame`): 12 kbps nominal @ 8 kHz (snaps to 8.00 kbps actual in MPEG-2.5 Layer III), 24 kbps @ 16 kHz, 48 kbps @ 16 kHz.
- **AAC** (`aac`): 16 kbps @ 16 kHz, 32 kbps @ 16 kHz.

## 4. Benchmarks, Threat Context & Evaluation Models
- **RAW-Bench** (Özer et al., Interspeech 2025, pp. 5023–5027; arXiv:2505.19663): Real-world audio watermarking benchmark highlighting neural codec vulnerability.
- **LatentAttack** (Dec 2026; arXiv:2612.40493v1): Black-box audio watermark removal leveraging latent spaces of Mimi, Qwen-12Hz, Fish S2, and MOSS codecs.
- **ClearerVoice-Studio** (Zhao et al., 2025; arXiv:2506.19398): `FRCRN_SE_16K` speech enhancement model (Apache-2.0).
- **Whisper `large-v3-turbo`** (`deepdml/faster-whisper-large-v3-turbo-ct2`, MIT): ASR utility evaluation on Kaggle GPU.
- **Speaker Similarity:** `microsoft/wavlm-base-plus-sv` (HF sha `feb593a6c2`, ungated) — cosine similarity of speaker embeddings.
- **Perceptual Quality:** Wideband `PESQ` (16 kHz), `STOI` (`pystoi`). `ViSQOL` checked during smoke test (dropped gracefully if Bazel/C++ build is unavailable on Kaggle container).

## 5. Datasets
- **LibriSpeech (SLR12):** Panayotov et al., ICASSP 2015, CC BY 4.0, 16 kHz mono FLAC (`dev-clean` & `test-clean`).
- **MUSAN (SLR17):** Snyder et al., 2015, CC BY 4.0 (10.5 GB full archive; use compact noise subset if fetched cleanly).
- **AISHELL-1 (SLR33):** Bu et al., 2017, Apache-2.0 Mandarin speech corpus (14.9 GB full archive; use compact test subset if fetched cleanly).

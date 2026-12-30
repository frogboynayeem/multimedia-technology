"""Score Whisper WER via faster-whisper on watermarked test-clean clips across all saved conditions."""

from __future__ import annotations

import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from audioseal import AudioSeal
from encodec import EncodecModel
from faster_whisper import WhisperModel
from huggingface_hub import hf_hub_download
from jiwer import wer as compute_corpus_wer

from src.codecs import run_ffmpeg_codec
from src.utils import align_signals, make_fixed_payload, normalize_text

SR = 16000
SEED_PAYLOAD = 20261230


def resample_np(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav.astype(np.float32)
    t = torch.from_numpy(wav).float().unsqueeze(0)
    return torchaudio.functional.resample(t, orig_sr, target_sr).squeeze(0).numpy().astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="results/manifests/test_clean_50.csv")
    parser.add_argument("--scores-csv", default="results/scores_test.csv")
    parser.add_argument("--demos-dir", default="demos")
    parser.add_argument("--model", default="base.en")
    parser.add_argument("--n-clips", type=int, default=20)
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(4)

    with Path(args.manifest).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[: args.n_clips]

    print(f"Loading faster-whisper ({args.model}, int8 CPU)...", flush=True)
    asr = WhisperModel(args.model, device="cpu", compute_type="int8")

    def transcribe(w: np.ndarray) -> str:
        segs, _ = asr.transcribe(
            w.astype(np.float32),
            language="en",
            beam_size=3,
            temperature=0.0,
            vad_filter=False,
            condition_on_previous_text=False,
            compression_ratio_threshold=2.2,
        )
        return normalize_text(" ".join(s.text.strip() for s in segs))

    as_gen = AudioSeal.load_generator("audioseal_wm_16bits").eval()
    payload_t = torch.from_numpy(make_fixed_payload(SEED_PAYLOAD, 16)).long().unsqueeze(0)

    def wm_clip(w: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(w).float().unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            return (t + as_gen.get_watermark(t, SR, message=payload_t)).squeeze().numpy().astype(np.float32)

    enc_model = EncodecModel.encodec_model_24khz().eval()

    def apply_encodec(w: np.ndarray, bw: float) -> np.ndarray:
        enc_model.set_target_bandwidth(bw)
        w24 = resample_np(w, SR, 24000)
        t = torch.from_numpy(w24).float().unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            dec24 = enc_model.decode(enc_model.encode(t)).squeeze().numpy().astype(np.float32)
        return resample_np(dec24, 24000, SR)

    sys.path.insert(0, "/tmp/WavTokenizer")
    from decoder.pretrained import WavTokenizer
    cfg_f = hf_hub_download("novateur/WavTokenizer-medium-speech-75token", "wavtokenizer_mediumdata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml")
    ckpt_f = hf_hub_download("novateur/WavTokenizer-medium-speech-75token", "wavtokenizer_medium_speech_320_24k.ckpt")
    wt_model = WavTokenizer.from_pretrained0802(cfg_f, ckpt_f).eval()

    def apply_wavtok(w: np.ndarray) -> np.ndarray:
        w24 = resample_np(w, SR, 24000)
        t = torch.from_numpy(w24).float().unsqueeze(0)
        bw_id = torch.tensor([0])
        with torch.no_grad():
            feats, _ = wt_model.encode_infer(t, bandwidth_id=bw_id)
            dec24 = wt_model.decode(feats, bandwidth_id=bw_id).squeeze().numpy().astype(np.float32)
        return resample_np(dec24, 24000, SR)

    items = []
    for r in rows:
        w, _ = sf.read(r["path"], dtype="float32")
        if w.ndim > 1: w = w.mean(axis=1)
        items.append((r["utt_id"], r["text_norm"], w, wm_clip(w)))

    cond_fns = [
        ("ref_wav", lambda w: w.copy()),
        ("opus_6k", lambda w: run_ffmpeg_codec(w, SR, "opus", {"bitrate": "6k", "application": "voip"})[0]),
        ("opus_12k", lambda w: run_ffmpeg_codec(w, SR, "opus", {"bitrate": "12k", "application": "voip"})[0]),
        ("opus_24k", lambda w: run_ffmpeg_codec(w, SR, "opus", {"bitrate": "24k", "application": "voip"})[0]),
        ("mp3_12k", lambda w: run_ffmpeg_codec(w, SR, "mp3", {"bitrate": "12k", "sample_rate": 8000})[0]),
        ("mp3_24k", lambda w: run_ffmpeg_codec(w, SR, "mp3", {"bitrate": "24k", "sample_rate": 16000})[0]),
        ("mp3_48k", lambda w: run_ffmpeg_codec(w, SR, "mp3", {"bitrate": "48k", "sample_rate": 16000})[0]),
        ("aac_16k", lambda w: run_ffmpeg_codec(w, SR, "aac", {"bitrate": "16k", "sample_rate": 16000})[0]),
        ("aac_32k", lambda w: run_ffmpeg_codec(w, SR, "aac", {"bitrate": "32k", "sample_rate": 16000})[0]),
        ("encodec_1.5k", lambda w: apply_encodec(w, 1.5)),
        ("encodec_3.0k", lambda w: apply_encodec(w, 3.0)),
        ("encodec_6.0k", lambda w: apply_encodec(w, 6.0)),
        ("wavtok_0.9k", apply_wavtok),
    ]

    df = pd.read_csv(args.scores_csv)
    if "hyp_norm" not in df.columns:
        df["hyp_norm"] = ""
    df["hyp_norm"] = df["hyp_norm"].fillna("").astype(str)

    # First transcribe saved demo WAVs for clearvoice_frcrn if present
    demos_dir = Path(args.demos_dir)
    for fp in sorted(demos_dir.glob("*_clearvoice_frcrn.wav")):
        uid = fp.name.replace("_clearvoice_frcrn.wav", "")
        w, _ = sf.read(str(fp), dtype="float32")
        hyp = transcribe(w)
        mask = (df["condition"] == "clearvoice_frcrn") & (df["utt_id"] == uid) & (df["is_watermarked"] == 1)
        df.loc[mask, "hyp_norm"] = hyp

    for cid, fn in cond_fns:
        tc = time.time()
        refs, hyps = [], []
        for uid, ref_norm, ctrl, wm in items:
            deg = fn(wm)
            _, deg_al, _ = align_signals(ctrl, deg, max_lag_samples=1600)
            hyp = transcribe(deg_al)
            mask = (df["condition"] == cid) & (df["utt_id"] == uid) & (df["is_watermarked"] == 1)
            df.loc[mask, "hyp_norm"] = hyp
            refs.append(ref_norm)
            hyps.append(hyp)
        # Also mirror ref_wav hyp onto control if empty just so wer_ctrl is populated cleanly for analysis
        w_val = compute_corpus_wer(refs, hyps)
        print(f"[ASR {args.model}] {cid:14s} | {time.time()-tc:4.1f}s | WER={w_val*100:.2f}% (n={len(refs)})", flush=True)

    df.to_csv(args.scores_csv, index=False)
    meta_path = Path(args.scores_csv).parent / "run_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["asr_model"] = f"faster-whisper {args.model} (int8 CPU, n={len(items)} clips/cond)"
        meta["whisper_runtime_s"] = round(time.time() - t0, 1)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Updated {args.scores_csv} with Whisper ({args.model}) WER in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

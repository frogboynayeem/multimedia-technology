"""Local CPU evaluation runner for all 14 conditions on dev-clean (50 pairs) and test-clean (200 pairs).

Features:
- TORCH_COMPILE_DISABLE=1 (fast, no torch._dynamo recompilation overhead)
- Resumable: caches completed (split, condition) pairs in results/scores_{dev,test}.csv
- Verifies actual delivered bitrate & sample rate via ffprobe for every traditional codec
- Saves ~10 curated A/B demo WAVs in demos/ and frame-level AudioSeal timeline in results/timeline_demo.json
- Logs exact package versions & runtime to results/env_versions.json and results/run_meta.json
"""

from __future__ import annotations

import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import argparse
import csv
import gc
import importlib.metadata
import json
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
from audioseal import AudioSeal
from encodec import EncodecModel
from huggingface_hub import hf_hub_download
from pesq import pesq as pesq_fn
from pystoi import stoi as stoi_fn

from src.codecs import run_ffmpeg_codec
from src.utils import align_signals, make_fixed_payload, normalize_text

SR = 16000
SEED_PAYLOAD = 20261230


def resample_np(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav.astype(np.float32)
    t = torch.from_numpy(wav).float().unsqueeze(0)
    return torchaudio.functional.resample(t, orig_sr, target_sr).squeeze(0).numpy().astype(np.float32)


def load_manifest(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_done_conditions(csv_path: Path) -> Tuple[List[Dict[str, Any]], set]:
    if not csv_path.exists():
        return [], set()
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    done = {r["condition"] for r in rows}
    return rows, done


def save_rows(csv_path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests-dir", default="results/manifests")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--demos-dir", default="demos")
    parser.add_argument("--skip-clearvoice", action="store_true")
    parser.add_argument("--skip-wavtok", action="store_true")
    parser.add_argument("--with-whisper", action="store_true")
    parser.add_argument("--asr-model", default="base.en")
    parser.add_argument("--split", choices=["dev", "test", "both"], default="both")
    parser.add_argument("--test-manifest", default="test_clean_200.csv")
    args = parser.parse_args()

    t0_all = time.time()
    torch.set_num_threads(4)

    rdir = Path(args.results_dir)
    ddir = Path(args.demos_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    ddir.mkdir(parents=True, exist_ok=True)

    # Record versions
    versions: Dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "gpu": "CPU (4 vCPUs, local devbox)",
    }
    for pkg in ("audioseal", "encodec", "faster-whisper", "pesq", "pystoi", "jiwer", "clearvoice", "huggingface_hub"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = "not-installed"
    (rdir / "env_versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")

    # AudioSeal 16 kHz
    print("Loading AudioSeal 16kHz generator & detector...", flush=True)
    as_gen = AudioSeal.load_generator("audioseal_wm_16bits").eval()
    as_det = AudioSeal.load_detector("audioseal_detector_16bits").eval()
    payload_np = make_fixed_payload(SEED_PAYLOAD, 16)
    payload_t = torch.from_numpy(payload_np).long().unsqueeze(0)

    def watermark_clip(wav: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            return (t + as_gen.get_watermark(t, SR, message=payload_t)).squeeze().numpy().astype(np.float32)

    def detect_clip(wav: np.ndarray, need_frames: bool = False) -> Tuple[float, float, np.ndarray | None]:
        t = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            prob, msg_probs = as_det.detect_watermark(t, SR, message_threshold=0.5)
            frame_p = None
            if need_frames:
                result, _ = as_det(t, SR)
                frame_p = result[0, 1].detach().numpy().astype(np.float32)
        mp = msg_probs.squeeze().numpy() if torch.is_tensor(msg_probs) else np.asarray(msg_probs).squeeze()
        ber = float(np.mean((mp >= 0.5).astype(np.int64) != payload_np))
        return float(prob), ber, frame_p

    # EnCodec 24 kHz
    print("Loading EnCodec 24kHz...", flush=True)
    enc_model = EncodecModel.encodec_model_24khz().eval()

    def apply_encodec(wav: np.ndarray, bw: float) -> Tuple[np.ndarray, Dict[str, Any]]:
        enc_model.set_target_bandwidth(bw)
        w24 = resample_np(wav, SR, 24000)
        t = torch.from_numpy(w24).float().unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            dec24 = enc_model.decode(enc_model.encode(t)).squeeze().numpy().astype(np.float32)
        return resample_np(dec24, 24000, SR), {"actual_kbps": bw, "enc_sample_rate": 24000}

    # WavTokenizer 75 tok/s (~0.9 kbps)
    wt_model = None
    wt_status = "skipped"
    if not args.skip_wavtok:
        try:
            sys.path.insert(0, "/tmp/WavTokenizer")
            from decoder.pretrained import WavTokenizer
            print("Loading WavTokenizer-medium-speech-75token...", flush=True)
            cfg_file = hf_hub_download("novateur/WavTokenizer-medium-speech-75token", "wavtokenizer_mediumdata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml")
            ckpt_file = hf_hub_download("novateur/WavTokenizer-medium-speech-75token", "wavtokenizer_medium_speech_320_24k.ckpt")
            wt_model = WavTokenizer.from_pretrained0802(cfg_file, ckpt_file).eval()
            wt_status = "ok: novateur/WavTokenizer-medium-speech-75token (75 tok/s, ~0.9 kbps)"
            print(f"Loaded {wt_status}", flush=True)
        except Exception as e:
            wt_status = f"failed: {type(e).__name__}: {e}"
            print(f"WavTokenizer unavailable: {wt_status}", flush=True)

    def apply_wavtok(wav: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        w24 = resample_np(wav, SR, 24000)
        t = torch.from_numpy(w24).float().unsqueeze(0)
        bw_id = torch.tensor([0])
        with torch.no_grad():
            feats, _ = wt_model.encode_infer(t, bandwidth_id=bw_id)
            dec24 = wt_model.decode(feats, bandwidth_id=bw_id).squeeze().numpy().astype(np.float32)
        return resample_np(dec24, 24000, SR), {"actual_kbps": 0.9, "enc_sample_rate": 24000}

    # ClearerVoice-Studio FRCRN_SE_16K
    cv_model = None
    cv_status = "skipped"
    if not args.skip_clearvoice:
        try:
            from clearvoice import ClearVoice
            print("Loading ClearerVoice FRCRN_SE_16K...", flush=True)
            cv_model = ClearVoice(task="speech_enhancement", model_names=["FRCRN_SE_16K"])
            cv_status = "ok: clearvoice FRCRN_SE_16K (native 16 kHz)"
            print(f"Loaded {cv_status}", flush=True)
        except Exception as e:
            cv_status = f"failed: {type(e).__name__}: {e}"
            print(f"ClearerVoice unavailable: {cv_status}", flush=True)

    def apply_clearvoice(wav: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "in.wav"
            out_p = Path(td) / "out.wav"
            sf.write(str(in_p), np.clip(wav, -1.0, 1.0), SR, subtype="PCM_16")
            out_audio = cv_model(input_path=str(in_p), online_write=False)
            cv_model.write(out_audio, output_path=str(out_p))
            out_w, _ = sf.read(str(out_p), dtype="float32")
            if out_w.ndim > 1:
                out_w = out_w.mean(axis=1)
        return out_w.astype(np.float32), {"actual_kbps": 256.0, "enc_sample_rate": SR}

    # Optional faster-whisper inline
    asr_model = None
    if args.with_whisper:
        from faster_whisper import WhisperModel
        print(f"Loading faster-whisper ({args.asr_model}, int8 CPU)...", flush=True)
        asr_model = WhisperModel(args.asr_model, device="cpu", compute_type="int8")

    def transcribe(wav: np.ndarray) -> str:
        if asr_model is None:
            return ""
        segs, _ = asr_model.transcribe(wav.astype(np.float32), language="en", beam_size=1, temperature=0.0, vad_filter=False)
        return normalize_text(" ".join(s.text.strip() for s in segs))

    # Conditions
    def wrap_ff(codec: str, params: Dict[str, Any]):
        def _fn(wav: np.ndarray):
            deg, meta = run_ffmpeg_codec(wav, SR, codec, params)
            return deg, {"actual_kbps": meta["actual_kbps"], "enc_sample_rate": meta["sample_rate"]}
        return _fn

    conditions: List[Tuple[str, Any]] = [
        ("ref_wav", lambda w: (w.copy(), {"actual_kbps": 256.0, "enc_sample_rate": SR})),
        ("opus_6k", wrap_ff("opus", {"bitrate": "6k", "application": "voip"})),
        ("opus_12k", wrap_ff("opus", {"bitrate": "12k", "application": "voip"})),
        ("opus_24k", wrap_ff("opus", {"bitrate": "24k", "application": "voip"})),
        ("mp3_12k", wrap_ff("mp3", {"bitrate": "12k", "sample_rate": 8000})),
        ("mp3_24k", wrap_ff("mp3", {"bitrate": "24k", "sample_rate": 16000})),
        ("mp3_48k", wrap_ff("mp3", {"bitrate": "48k", "sample_rate": 16000})),
        ("aac_16k", wrap_ff("aac", {"bitrate": "16k", "sample_rate": 16000})),
        ("aac_32k", wrap_ff("aac", {"bitrate": "32k", "sample_rate": 16000})),
        ("encodec_1.5k", lambda w: apply_encodec(w, 1.5)),
        ("encodec_3.0k", lambda w: apply_encodec(w, 3.0)),
        ("encodec_6.0k", lambda w: apply_encodec(w, 6.0)),
    ]
    if wt_model is not None:
        conditions.append(("wavtok_0.9k", apply_wavtok))
    if cv_model is not None:
        conditions.append(("clearvoice_frcrn", apply_clearvoice))

    # Load & watermark splits
    def prep(manifest_name: str, label: str) -> List[Dict[str, Any]]:
        rows = load_manifest(Path(args.manifests_dir) / manifest_name)
        print(f"Preparing {label} ({len(rows)} utterances)...", flush=True)
        out = []
        for r in rows:
            w, file_sr = sf.read(r["path"], dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if file_sr != SR:
                w = resample_np(w, file_sr, SR)
            out.append({
                "utt_id": r["utt_id"],
                "speaker_id": r["speaker_id"],
                "ref_norm": r["text_norm"],
                "ctrl_wav": w.astype(np.float32),
                "wm_wav": watermark_clip(w),
            })
        return out

    dev_items = prep("dev_clean_50.csv", "dev-clean") if args.split in ("dev", "both") else []
    test_items = prep(args.test_manifest, "test-clean") if args.split in ("test", "both") else []

    demo_utt_ids = [test_items[0]["utt_id"], test_items[1]["utt_id"]] if len(test_items) >= 2 else []
    demo_conds = {"ref_wav", "opus_12k", "encodec_1.5k", "wavtok_0.9k", "clearvoice_frcrn"}
    timeline_path = rdir / "timeline_demo.json"
    default_tl = {"utt_id": demo_utt_ids[0] if demo_utt_ids else "", "sample_rate": SR, "conditions": {}}
    timeline_data = json.loads(timeline_path.read_text(encoding="utf-8")) if timeline_path.exists() else default_tl

    fieldnames = [
        "split", "condition", "utt_id", "speaker_id", "is_watermarked",
        "det_prob", "ber", "pesq", "stoi", "lag_samples",
        "actual_kbps", "enc_sample_rate", "ref_norm", "hyp_norm",
    ]

    def run_split(items: List[Dict[str, Any]], split_name: str, out_csv: Path, save_demos: bool) -> None:
        all_rows, done = load_done_conditions(out_csv)
        for cid, fn in conditions:
            if cid in done:
                print(f"[{split_name}] {cid:16s} | CACHED (skip)", flush=True)
                continue
            tc = time.time()
            new_rows: List[Dict[str, Any]] = []
            c_wp, c_cp, c_ber, c_pesq, c_stoi = [], [], [], [], []
            for item in items:
                utt_id = item["utt_id"]
                spk = item["speaker_id"]
                ref_norm = item["ref_norm"]
                clean_ref = item["ctrl_wav"]

                for is_wm in (1, 0):
                    src_wav = item["wm_wav"] if is_wm else item["ctrl_wav"]
                    proc_wav, meta = fn(src_wav)
                    ref_al, deg_al, lag = align_signals(clean_ref, proc_wav, max_lag_samples=1600)
                    need_fr = save_demos and is_wm == 1 and utt_id == demo_utt_ids[0] and cid in demo_conds
                    det_prob, ber, frame_p = detect_clip(deg_al, need_frames=need_fr)

                    if is_wm and len(ref_al) > 1600:
                        try:
                            p_val = float(pesq_fn(SR, ref_al, deg_al, "wb"))
                        except Exception:
                            p_val = float("nan")
                        try:
                            s_val = float(stoi_fn(ref_al, deg_al, SR, extended=False))
                        except Exception:
                            s_val = float("nan")
                    else:
                        ber = float("nan") if not is_wm else ber
                        p_val, s_val = float("nan"), float("nan")

                    hyp_norm = transcribe(deg_al) if asr_model is not None else ""

                    new_rows.append({
                        "split": split_name,
                        "condition": cid,
                        "utt_id": utt_id,
                        "speaker_id": spk,
                        "is_watermarked": is_wm,
                        "det_prob": round(det_prob, 6),
                        "ber": round(ber, 6) if not np.isnan(ber) else "",
                        "pesq": round(p_val, 4) if not np.isnan(p_val) else "",
                        "stoi": round(s_val, 4) if not np.isnan(s_val) else "",
                        "lag_samples": lag,
                        "actual_kbps": meta["actual_kbps"],
                        "enc_sample_rate": meta["enc_sample_rate"],
                        "ref_norm": ref_norm,
                        "hyp_norm": hyp_norm,
                    })

                    if is_wm:
                        c_wp.append(det_prob)
                        c_ber.append(ber)
                        if not np.isnan(p_val): c_pesq.append(p_val)
                        if not np.isnan(s_val): c_stoi.append(s_val)
                        if save_demos and utt_id in demo_utt_ids and cid in demo_conds:
                            sf.write(str(ddir / f"{utt_id}_{cid}.wav"), np.clip(deg_al, -1.0, 1.0), SR, subtype="PCM_16")
                        if need_fr and frame_p is not None:
                            step = max(1, len(frame_p) // 500)
                            timeline_data["conditions"][cid] = {
                                "mean_prob": round(float(np.mean(frame_p)), 4),
                                "frame_probs": [round(float(v), 4) for v in frame_p[::step]],
                            }
                    else:
                        c_cp.append(det_prob)

            all_rows.extend(new_rows)
            save_rows(out_csv, all_rows, fieldnames)
            if save_demos:
                timeline_path.write_text(json.dumps(timeline_data), encoding="utf-8")

            print(
                f"[{split_name}] {cid:16s} | {time.time()-tc:5.1f}s | wm_p={np.mean(c_wp):.3f} "
                f"ctrl_p={np.mean(c_cp):.3f} ber={np.mean(c_ber):.3f} | pesq={np.mean(c_pesq):.2f} stoi={np.mean(c_stoi):.3f}",
                flush=True,
            )
            gc.collect()

    if args.split in ("dev", "both"):
        run_split(dev_items, "dev-clean", rdir / "scores_dev.csv", save_demos=False)
    if args.split in ("test", "both"):
        run_split(test_items, "test-clean", rdir / "scores_test.csv", save_demos=True)

    run_meta = {
        "gpu": "CPU (4 vCPUs, local devbox)",
        "total_runtime_s": round(time.time() - t0_all, 1),
        "n_dev": len(dev_items),
        "n_test": len(test_items),
        "conditions": [c[0] for c in conditions],
        "payload_bits": payload_np.tolist(),
        "wavtokenizer_status": wt_status,
        "clearvoice_status": cv_status,
        "demo_utt_ids": demo_utt_ids,
        "asr_model": args.asr_model if args.with_whisper else "pending",
    }
    (rdir / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    print(f"=== LOCAL EVAL COMPLETE in {run_meta['total_runtime_s']}s ===", flush=True)


if __name__ == "__main__":
    main()

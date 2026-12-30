"""Traditional codec round-trip helpers (ffmpeg) with verified ffprobe metadata."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import soundfile as sf

from src.utils import ffprobe_info


def run_ffmpeg_codec(
    wav: np.ndarray,
    sr: int,
    codec: str,
    params: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Encode and decode mono audio through ffmpeg, resample back to `sr`, return (audio, ffprobe_meta)."""
    wav = np.asarray(wav, dtype=np.float32).squeeze()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        in_wav = td_path / "in.wav"
        dec_wav = td_path / "dec.wav"
        sf.write(str(in_wav), wav, sr, subtype="PCM_16")

        if codec == "opus":
            enc_path = td_path / "enc.ogg"
            bitrate = str(params["bitrate"])
            app = str(params.get("application", "voip"))
            enc_cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(in_wav),
                "-c:a", "libopus",
                "-b:a", bitrate,
                "-vbr", "on",
                "-application", app,
                "-ac", "1",
                str(enc_path),
            ]
        elif codec == "mp3":
            enc_path = td_path / "enc.mp3"
            bitrate = str(params["bitrate"])
            target_sr = int(params.get("sample_rate", sr))
            enc_cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(in_wav),
                "-ar", str(target_sr),
                "-ac", "1",
                "-c:a", "libmp3lame",
                "-b:a", bitrate,
                str(enc_path),
            ]
        elif codec == "aac":
            enc_path = td_path / "enc.m4a"
            bitrate = str(params["bitrate"])
            target_sr = int(params.get("sample_rate", sr))
            enc_cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(in_wav),
                "-ar", str(target_sr),
                "-ac", "1",
                "-c:a", "aac",
                "-b:a", bitrate,
                str(enc_path),
            ]
        else:
            raise ValueError(f"Unsupported ffmpeg codec: {codec}")

        subprocess.run(enc_cmd, check=True)
        meta = ffprobe_info(enc_path)

        dec_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(enc_path),
            "-ar", str(sr),
            "-ac", "1",
            "-c:a", "pcm_s16le",
            str(dec_wav),
        ]
        subprocess.run(dec_cmd, check=True)
        out_wav, out_sr = sf.read(str(dec_wav), dtype="float32")
        assert out_sr == sr
        if out_wav.ndim > 1:
            out_wav = out_wav.mean(axis=1)

    return out_wav.astype(np.float32), meta

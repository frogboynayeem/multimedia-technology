"""Deterministic, speaker-balanced LibriSpeech selection (50 dev-clean, 10 pilot, 200 test-clean)."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import soundfile as sf
import yaml

from src.utils import normalize_text


def scan_split(split_dir: Path, min_dur: float, max_dur: float) -> List[Dict]:
    """Scan a LibriSpeech split directory and return utterance metadata sorted deterministically."""
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    transcripts: Dict[str, str] = {}
    for trans_path in sorted(split_dir.rglob("*.trans.txt")):
        for line in trans_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(" ", 1)
            if len(parts) == 2:
                transcripts[parts[0]] = parts[1].strip()

    items: List[Dict] = []
    for flac_path in sorted(split_dir.rglob("*.flac")):
        utt_id = flac_path.stem
        if utt_id not in transcripts:
            continue
        info = sf.info(str(flac_path))
        if info.samplerate != 16000:
            continue
        dur = float(info.duration)
        if not (min_dur <= dur <= max_dur):
            continue
        # LibriSpeech layout: <split>/<speaker_id>/<chapter_id>/<utt_id>.flac
        speaker_id = flac_path.parts[-3]
        chapter_id = flac_path.parts[-2]
        items.append(
            {
                "utt_id": utt_id,
                "speaker_id": speaker_id,
                "chapter_id": chapter_id,
                "duration_s": round(dur, 4),
                "sample_rate": info.samplerate,
                "text": transcripts[utt_id],
                "text_norm": normalize_text(transcripts[utt_id]),
                "path": str(flac_path),
            }
        )
    return items


def select_speaker_balanced(items: List[Dict], n: int, seed: int) -> List[Dict]:
    """Round-robin sample across speakers using a fixed RNG seed."""
    rng = random.Random(seed)
    by_spk: Dict[str, List[Dict]] = defaultdict(list)
    for it in items:
        by_spk[it["speaker_id"]].append(it)

    speakers = sorted(by_spk.keys())
    for spk in speakers:
        rng.shuffle(by_spk[spk])
    rng.shuffle(speakers)

    selected: List[Dict] = []
    idx = 0
    while len(selected) < n:
        progressed = False
        for spk in speakers:
            if idx < len(by_spk[spk]):
                selected.append(by_spk[spk][idx])
                progressed = True
                if len(selected) >= n:
                    break
        if not progressed:
            break
        idx += 1

    if len(selected) < n:
        raise RuntimeError(f"Requested {n} utterances, but only {len(selected)} available.")
    return sorted(selected, key=lambda x: x["utt_id"])


def write_manifest(rows: List[Dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["utt_id", "speaker_id", "chapter_id", "duration_s", "sample_rate", "text", "text_norm", "path"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", default="/home/antigravity/data_cache/LibriSpeech")
    parser.add_argument("--out-dir", default="results/manifests")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    seed = int(cfg["seeds"]["data_selection"])
    min_d = float(cfg["data"]["min_duration_s"])
    max_d = float(cfg["data"]["max_duration_s"])

    dev_items = scan_split(data_root / cfg["data"]["dev_split"], min_d, max_d)
    test_items = scan_split(data_root / cfg["data"]["test_split"], min_d, max_d)

    dev_sel = select_speaker_balanced(dev_items, int(cfg["data"]["n_dev"]), seed=seed)
    pilot_sel = select_speaker_balanced(dev_sel, int(cfg["data"]["n_pilot"]), seed=seed + 1)
    test_sel = select_speaker_balanced(test_items, int(cfg["data"]["n_test"]), seed=seed + 2)

    dev_ids = {r["utt_id"] for r in dev_sel}
    test_ids = {r["utt_id"] for r in test_sel}
    dev_spks = {r["speaker_id"] for r in dev_sel}
    test_spks = {r["speaker_id"] for r in test_sel}
    assert dev_ids.isdisjoint(test_ids), "Utterance overlap between dev-clean and test-clean!"
    assert dev_spks.isdisjoint(test_spks), "Speaker overlap between dev-clean and test-clean!"

    write_manifest(dev_sel, out_dir / "dev_clean_50.csv")
    write_manifest(pilot_sel, out_dir / "pilot_dev_10.csv")
    write_manifest(test_sel, out_dir / "test_clean_200.csv")

    print(
        f"dev-clean: {len(dev_sel)} utts ({len(dev_spks)} speakers), "
        f"pilot: {len(pilot_sel)} utts, "
        f"test-clean: {len(test_sel)} utts ({len(test_spks)} speakers)"
    )


if __name__ == "__main__":
    main()

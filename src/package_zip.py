"""Create supplementary code ZIP archive excluding audio datasets, temp files, and secrets."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


INCLUDE_DIRS = ["configs", "src", "tests", "results", "figures"]
INCLUDE_FILES = ["README.md", "STATUS.md", "LOG.md", "DEFENSE.md", "RUBRIC.md", "DECISIONS.md", "RESEARCH.md", "PLAN.md", "FINAL_STATUS.md", "Makefile", "requirements.txt", ".gitignore"]
SKIP_EXTS = {".flac", ".mp3", ".ogg", ".m4a", ".aac", ".tar.gz", ".pyc", ".pyo", ".zip"}


def build_zip(out_path: Path, root: Path = Path(".")) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in INCLUDE_FILES:
            fp = root / fname
            if fp.exists() and fp.is_file():
                zf.write(fp, arcname=fname)
                count += 1
        for dname in INCLUDE_DIRS:
            dp = root / dname
            if not dp.exists():
                continue
            for fp in sorted(dp.rglob("*")):
                if not fp.is_file():
                    continue
                if "__pycache__" in fp.parts or ".pytest_cache" in fp.parts:
                    continue
                if fp.suffix.lower() in SKIP_EXTS:
                    continue
                rel = fp.relative_to(root)
                zf.write(fp, arcname=str(rel))
                count += 1
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Created {out_path} ({count} files, {mb:.2f} MB)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="deliverables/MoshfiqurRahmanNayeem+2023030060_code.zip")
    args = parser.parse_args()
    build_zip(Path(args.out))


if __name__ == "__main__":
    main()

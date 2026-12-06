"""Download the Watkins audio and check it against the split CSVs.

The audio is not in the repository (6.7 GB, and WHOI does not allow redistribution; see DATA.md).
This script downloads the full-cuts zip from its archive.org copy (resumable, MD5-checked),
extracts it to <WATKINS_ROOT>/raw/<species>/<year>/<file>.wav, and checks that every clip in
data/splits/ is present.

Usage:
    python scripts/download_watkins.py                 # download + extract + check
    python scripts/download_watkins.py --check-only    # audio already in place (e.g. from the önlab project)
"""
import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.data import all_clips  # noqa: E402

URL = ("https://archive.org/download/watkins-marine-mammal-sound-database-full-cuts/"
       "Watkins_Marine_Mammal_Sound_Database_full_cuts.zip")
SIZE = 6_692_197_028
MD5 = "bff18425f99948492db44badf1468331"
TOP = "Watkins_Marine_Mammal_Sound_Database/"


def download(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = dest.stat().st_size if dest.exists() else 0
    if have == SIZE:
        print("zip already downloaded")
        return
    req = urllib.request.Request(URL, headers={"Range": f"bytes={have}-", "User-Agent": "whalelora-download"})
    with urllib.request.urlopen(req) as r, open(dest, "ab" if have else "wb") as f:
        done = have
        while chunk := r.read(8 * 2**20):
            f.write(chunk)
            done += len(chunk)
            print(f"\r{done / 2**30:5.2f} / {SIZE / 2**30:.2f} GB", end="", flush=True)
    print()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(16 * 2**20):
            h.update(chunk)
    return h.hexdigest()


def extract(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path) as z:
        members = [i for i in z.infolist() if not i.is_dir() and i.filename.startswith(TOP)]
        for n, info in enumerate(members, 1):
            target = config.RAW_DIR / info.filename[len(TOP):]
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=2**20)
            if n % 1000 == 0:
                print(f"extracted {n} of {len(members)}", flush=True)


def check() -> int:
    clips = all_clips()
    missing = [p for p in clips.path if not (config.RAW_DIR / p).exists()]
    print(f"{len(clips) - len(missing)} of {len(clips)} clips found in {config.RAW_DIR}")
    for p in missing[:10]:
        print("  missing:", p)
    return 1 if missing else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--zip", type=Path, default=config.WATKINS_ROOT / "watkins_full_cuts.zip")
    a = ap.parse_args()
    if not a.check_only:
        download(a.zip)
        print("checking MD5 …")
        if md5(a.zip) != MD5:
            print("MD5 mismatch: delete the zip and download again", file=sys.stderr)
            return 1
        extract(a.zip)
    return check()


if __name__ == "__main__":
    sys.exit(main())

"""Copy the SDFVD videos into the test set folders data/real and data/fake.

Download first (from the repository root, about 180 MB):
    hf download Hemgg/SDFVD-video-dataset --repo-type dataset --local-dir data/sdfvd
Then:
    python scripts/prepare_sdfvd.py

Files are renamed to sdfvd_<original name> (e.g. Real/v1.mp4 -> data/real/sdfvd_v1.mp4),
so videos from other sources can sit next to them.
"""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=ROOT / "data" / "sdfvd", help="SDFVD download folder")
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="test set folder with real/ and fake/")
    args = parser.parse_args()

    for src_folder, dst_folder in [("Real", "real"), ("Fake", "fake")]:
        videos = sorted((args.src / src_folder).glob("*.mp4"))
        if not videos:
            raise SystemExit(f"No videos in {args.src / src_folder}. Download SDFVD first (see the top of this file).")
        dst = args.data / dst_folder
        dst.mkdir(parents=True, exist_ok=True)
        for video in videos:
            shutil.copy2(video, dst / f"sdfvd_{video.name}")
        print(f"{len(videos)} videos -> {dst}")


if __name__ == "__main__":
    main()

"""Download small samples of two public datasets into data/audio (about 250 MB of downloads).

    python scripts/prepare_audio_sets.py

- In-the-Wild (English): 50 real + 50 fake clips, read directly from the 8 GB zip without downloading all of it.
- FLEURS (Hebrew): 50 real clips from the dev split.
The choice of clips is fixed, so everyone gets the same files. Sources and licenses: data/audio/README.md
"""

import csv
import io
import random
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfFileSystem, hf_hub_download

AUDIO = Path(__file__).resolve().parent.parent / "data" / "audio"
ITW_ZIP = "datasets/mueller91/In-The-Wild/release_in_the_wild.zip"
N = 50
MIN_BYTES = 8 * 16000 * 4  # at least 8 seconds (the files are 16 kHz, 32-bit float)


def pick_across_speakers(rows, n):
    """Pick n rows, taking one per speaker in turn so no speaker dominates."""
    random.Random(0).shuffle(rows)
    seen = {}
    for row in rows:
        row["turn"] = seen[row["speaker"]] = seen.get(row["speaker"], 0) + 1
    return sorted(rows, key=lambda r: r["turn"])[:n]


def prepare_in_the_wild():
    fs = HfFileSystem()
    with zipfile.ZipFile(fs.open(ITW_ZIP, block_size=2**20)) as z:
        sizes = {Path(i.filename).name: i for i in z.infolist() if "__MACOSX" not in i.filename}
        rows = list(csv.DictReader(io.TextIOWrapper(z.open(sizes["meta.csv"]), "utf-8")))
    rows = [r for r in rows if sizes[r["file"]].file_size >= MIN_BYTES]

    def save(job):
        info, target = job
        with zipfile.ZipFile(fs.open(ITW_ZIP, block_size=2**20)) as z:
            target.write_bytes(z.read(info))

    jobs = []
    for label, folder in [("bona-fide", "real"), ("spoof", "fake")]:
        for r in pick_across_speakers([r for r in rows if r["label"] == label], N):
            jobs.append((sizes[r["file"]], AUDIO / folder / f"itw_{Path(r['file']).stem}_en.wav"))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(save, [j for j in jobs if not j[1].exists()]))
    print(f"In-the-Wild: {len(jobs)} clips")


def prepare_fleurs_hebrew():
    path = hf_hub_download("google/fleurs", "data/he_il/audio/dev.tar.gz", repo_type="dataset")
    with tarfile.open(path) as tar:
        members = sorted((m for m in tar if m.isfile() and m.name.endswith(".wav")), key=lambda m: m.name)
        chosen = random.Random(0).sample(members, N)
        for m in chosen:
            (AUDIO / "real" / f"fleurs_{Path(m.name).stem}_he.wav").write_bytes(tar.extractfile(m).read())
    print(f"FLEURS Hebrew: {len(chosen)} clips")


if __name__ == "__main__":
    for name in ("real", "fake"):
        (AUDIO / name).mkdir(parents=True, exist_ok=True)
    prepare_fleurs_hebrew()
    prepare_in_the_wild()

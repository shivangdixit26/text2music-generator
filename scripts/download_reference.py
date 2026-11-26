"""
download_reference.py - OPTIONAL: fetch openly licensed real music for FAD / KL.

FAD and KL compare generated music with REAL music. MusicCaps only gives
YouTube IDs, and we do not scrape YouTube. Instead this script takes clips
from the Free Music Archive (FMA-small, Defferrard et al., ISMIR 2017) as
re-packed on Hugging Face: benjamin-paine/free-music-archive-small.

Licence check (done per track, from the dataset's own licence columns):
  * keep a track only if its licence allows derivatives AND commercial use
    -> in practice CC-BY and CC-BY-SA (attribution required);
  * prefer instrumental tracks (the generated music is instrumental);
  * every kept clip is listed in data/reference/ATTRIBUTION.csv
    (title, artist, URL, licence), as CC-BY requires.

Each track is cut to a 10-second excerpt from its middle and saved as
32 kHz mono WAV in data/reference/ (git-ignored).

    python scripts/download_reference.py            # 40 clips (default)
    python scripts/download_reference.py --n 60

Only the parts of the parquet file that are needed are downloaded.
"""

import argparse
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import config  # noqa: E402
from src import audio_utils  # noqa: E402

REPO = "benjamin-paine/free-music-archive-small"
SHARDS = [f"datasets/{REPO}/data/train-{i:05d}-of-00015.parquet" for i in range(15)]
LICENSE_NAMES = {  # class labels of the `license` column (from the dataset card)
    0: "CC-BY 1.0", 1: "CC-BY 2.0", 2: "CC-BY 2.5", 3: "CC-BY 3.0", 4: "CC-BY 4.0",
    24: "CC-BY-SA 2.0", 25: "CC-BY-SA 2.5", 26: "CC-BY-SA 3.0", 27: "CC-BY-SA 4.0",
}
EXCERPT_S = 10.0
TARGET_SR = 32000
META_COLUMNS = ["title", "artist", "url", "license", "allow_commercial_use",
                "allow_derivatives", "instrumental"]


def excerpt(wave: np.ndarray, sr: int, seconds: float = EXCERPT_S) -> np.ndarray:
    """A `seconds`-long piece from the middle of the track."""
    n = int(seconds * sr)
    if len(wave) <= n:
        return wave
    start = (len(wave) - n) // 2
    return wave[start:start + n]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=40, help="number of clips (FAD needs >= 30)")
    parser.add_argument("--allow-vocals", action="store_true", help="also accept non-instrumental tracks")
    args = parser.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    out_dir = config.REFERENCE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    kept = []
    print(f"Collecting {args.n} openly licensed clips from {REPO} ...")

    for shard in SHARDS:
        if len(kept) >= args.n:
            break
        with fs.open(shard, "rb", block_size=8 * 1024 * 1024) as f:
            parquet = pq.ParquetFile(f)
            for group in range(parquet.num_row_groups):
                if len(kept) >= args.n:
                    break
                # 1) read only the small metadata columns and decide which rows to keep
                meta = parquet.read_row_group(group, columns=META_COLUMNS).to_pylist()
                wanted = [i for i, row in enumerate(meta)
                          if row["license"] in LICENSE_NAMES and row["allow_derivatives"]
                          and row["allow_commercial_use"] and (row["instrumental"] or args.allow_vocals)]
                if not wanted:
                    continue
                # 2) read the audio column of this row group only if something passed the filter
                audio = parquet.read_row_group(group, columns=["audio"]).column("audio").to_pylist()
                for i in wanted:
                    if len(kept) >= args.n:
                        break
                    row = meta[i]
                    try:
                        wave, sr = audio_utils.load_audio(io.BytesIO(audio[i]["bytes"]))
                    except Exception:
                        continue
                    if len(wave) < EXCERPT_S * sr:
                        continue
                    clip = audio_utils.peak_normalize(audio_utils.resample(excerpt(wave, sr), sr, TARGET_SR), -1.0)
                    name = f"fma_{len(kept):03d}.wav"
                    audio_utils.save_wav(out_dir / name, clip, TARGET_SR)
                    kept.append({"file": name, "title": row["title"], "artist": row["artist"],
                                 "url": row["url"], "license": LICENSE_NAMES[row["license"]],
                                 "excerpt": f"{EXCERPT_S:.0f} s from the middle, mono, {TARGET_SR} Hz"})
                    print(f"  {name}: {row['artist']} - {row['title']} ({LICENSE_NAMES[row['license']]})")

    with open(out_dir / "ATTRIBUTION.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "title", "artist", "url", "license", "excerpt"])
        writer.writeheader()
        writer.writerows(kept)
    print(f"\nSaved {len(kept)} clips to {out_dir} (+ ATTRIBUTION.csv). "
          f"Now run `python scripts/evaluate.py` to compute FAD and KL.")
    if len(kept) < config.MIN_REFERENCE_CLIPS:
        print(f"Warning: FAD needs at least {config.MIN_REFERENCE_CLIPS} clips.")


if __name__ == "__main__":
    main()

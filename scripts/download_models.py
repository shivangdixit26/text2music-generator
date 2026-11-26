"""
download_models.py - fetch all model weights in advance (about 14 GB).

Run this once, at home, before presentation day, so nothing has to download
during the demo. Only the weight files the code actually loads are fetched
(safetensors where available, no duplicate .bin files).

    python scripts/download_models.py               # all models
    python scripts/download_models.py --skip melody  # everything except MusicGen-Melody (saves 6.2 GB)

Files go to the Hugging Face cache (~/.cache/huggingface/hub). If the
download is interrupted, run the command again - finished files are kept.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402

# (key, repo, file patterns, approximate size)
MODELS = [
    ("musicgen", config.MUSICGEN_MODEL_ID, ["*.json", "*.model", "model.safetensors"], "2.4 GB"),
    ("clap", config.CLAP_MODEL_ID, ["*.json", "*.txt", "pytorch_model.bin"], "0.6 GB"),
    ("audioldm2", config.AUDIOLDM2_MODEL_ID,
     ["*.json", "*/*.json", "*/*.txt", "*/*.model", "*/*.safetensors"], "4.5 GB"),
    ("ast", config.AST_MODEL_ID, ["*.json", "model.safetensors"], "0.35 GB"),
    ("melody", config.MELODY_MODEL_ID, ["*.json", "*.model", "model-*.safetensors"], "6.2 GB"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip", nargs="*", default=[], choices=[m[0] for m in MODELS])
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    for key, repo, patterns, size in MODELS:
        if key in args.skip:
            print(f"skip  {repo}")
            continue
        print(f"get   {repo} (~{size}) ...", flush=True)
        start = time.time()
        for attempt in range(1, 6):
            try:
                path = snapshot_download(repo, allow_patterns=patterns)
                print(f"done  {repo} in {time.time() - start:.0f} s  ->  {path}")
                break
            except Exception as error:   # network hiccup: wait and resume
                print(f"      attempt {attempt} failed ({type(error).__name__}: {error}); retrying in 10 s")
                time.sleep(10)
        else:
            sys.exit(f"Could not download {repo}. Check the internet connection and run again.")
    print("\nAll requested models are in the Hugging Face cache. Next: python scripts/smoke_test.py")


if __name__ == "__main__":
    main()

# Reference clips for FAD and KL (optional)

FAD and KL compare generated music with **real** music. Put 30 or more real,
royalty-free or Creative-Commons music clips here (WAV, MP3, FLAC or OGG,
ideally about 10 s each). Then run:

```
python scripts/evaluate.py
```

Two ways to fill this folder:

1. **Your own clips.** Use any music you have the right to use, for example
   CC-licensed tracks from freemusicarchive.org or ccMixter.
2. **Automatic.** Run `python scripts/download_reference.py`. It takes 40 instrumental
   clips from the Free Music Archive (FMA-small, Hugging Face
   `benjamin-paine/free-music-archive-small`). It keeps only tracks whose licence
   allows derivatives and commercial use (CC-BY / CC-BY-SA), and writes
   `ATTRIBUTION.csv` with title, artist, URL and licence for every clip.

Notes:

- MusicCaps only gives YouTube IDs. This project does **not** download from YouTube.
- With fewer clips than the embedding size (512 for CLAP), the covariance used by FAD is
  rank-deficient. FAD is then only useful for comparing the two models against the *same*
  reference set, not as an absolute number. `evaluate.py` prints a warning when this applies.
- Everything in this folder except this README is git-ignored.

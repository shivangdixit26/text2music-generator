# samples/

Pre-generated clips for the instant **Sample Gallery**, the **Blind Listening Test** and the evaluation.

Created by:

```bash
python scripts/generate_samples.py --seeds 0        # or --seeds 0 1 2 for the full set
```

Layout: `musicgen/<genre>_seed<k>.wav`, `audioldm2/<genre>_seed<k>.wav`,
`melody/test_melody.wav` + two hum-to-music examples, and `metadata.json`, which records the prompt,
genre, model, seed, duration, sample rate, generation time and device for every clip.
Every WAV carries an "AI-generated" note in its metadata. Commit this folder after generating, so the
demo works on any machine without regenerating.

"""
smoke_test.py - quick check that every model loads and runs on this machine.

Runs a short (3-second) generation with MusicGen, AudioLDM 2 and
MusicGen-Melody, then embeds the clips with CLAP (and, optionally, the
AudioSet classifier used for KL). Exits with code 1 if anything fails.

    python scripts/smoke_test.py                 # all models, 3 s clips
    python scripts/smoke_test.py --only musicgen clap
    python scripts/smoke_test.py --steps 100     # AudioLDM 2 with the full 100 steps

The clips are written to outputs/smoke/ so you can listen to them.
"""

import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from src import device as dev  # noqa: E402

if not dev.torch_available():
    sys.exit(f"PyTorch could not be loaded ({dev.TORCH_ERROR}).\n"
             "Run this script where PyTorch works, e.g. Google Colab (notebooks/Text2Music_Colab.ipynb).")
import torch  # noqa: E402

import config  # noqa: E402
import prompts  # noqa: E402
from src import audio_utils  # noqa: E402

OUT_DIR = config.OUTPUTS_DIR / "smoke"


def check_wave(wave: np.ndarray, sr: int, expected_sr: int, expected_s: float) -> str:
    """Raise an error if the clip is broken; otherwise return a short description."""
    assert isinstance(wave, np.ndarray) and wave.ndim == 1, f"expected a 1-D array, got {getattr(wave, 'shape', None)}"
    assert sr == expected_sr, f"sample rate {sr}, expected {expected_sr}"
    assert np.isfinite(wave).all(), "waveform contains NaN or Inf"
    length = len(wave) / sr
    assert length >= 0.8 * expected_s, f"clip is {length:.2f} s, expected about {expected_s} s"
    rms = float(np.sqrt(np.mean(wave**2)))
    assert rms > 1e-4, f"clip is silent (RMS {rms:.2e})"
    return f"{length:.2f} s @ {sr} Hz, RMS {rms:.3f}"


def reset_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_gb() -> float:
    return torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--duration", type=float, default=3.0, help="clip length in seconds (default 3)")
    parser.add_argument("--steps", type=int, default=20, help="AudioLDM 2 denoising steps (default 20, full run uses 100)")
    parser.add_argument("--only", nargs="*", default=["musicgen", "audioldm2", "melody", "clap", "ast"],
                        help="which parts to test")
    args = parser.parse_args()

    import diffusers
    import transformers

    print("=" * 70)
    print("SMOKE TEST")
    print(f"  device       : {dev.device_summary()}")
    print(f"  python       : {platform.python_version()}")
    print(f"  torch        : {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"  transformers : {transformers.__version__}")
    print(f"  diffusers    : {diffusers.__version__}")
    print("=" * 70)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prompt = prompts.PROMPTS[0]["prompt"]
    clips, results = {}, {}

    def run(name, fn):
        print(f"\n--- {name} ---")
        reset_peak()
        start = time.perf_counter()
        try:
            info = fn()
            results[name] = {"ok": True, "info": info, "wall_s": round(time.perf_counter() - start, 1),
                             "peak_vram_gb": round(peak_gb(), 2)}
            print(f"PASS  {info}  (total {results[name]['wall_s']} s incl. loading, "
                  f"peak VRAM {results[name]['peak_vram_gb']} GB)")
        except Exception as error:  # report and keep going with the other models
            traceback.print_exc()
            results[name] = {"ok": False, "info": f"{type(error).__name__}: {error}"}
            print(f"FAIL  {results[name]['info']}")

    if "musicgen" in args.only:
        def t_musicgen():
            from src import musicgen_gen
            wave, sr, secs = musicgen_gen.generate(prompt, args.duration, seed=0)
            desc = check_wave(wave, sr, 32000, args.duration)
            audio_utils.save_wav(OUT_DIR / "musicgen.wav", wave, sr, comment="AI-generated (MusicGen)")
            clips["musicgen"] = (wave, sr)
            musicgen_gen.unload_model()
            return f"{desc}, generation {secs:.1f} s"
        run("MusicGen", t_musicgen)

    if "audioldm2" in args.only:
        def t_audioldm2():
            from src import audioldm2_gen
            wave, sr, secs = audioldm2_gen.generate(prompt, args.duration, seed=0, num_inference_steps=args.steps)
            desc = check_wave(wave, sr, 16000, args.duration)
            audio_utils.save_wav(OUT_DIR / "audioldm2.wav", wave, sr, comment="AI-generated (AudioLDM 2)")
            clips["audioldm2"] = (wave, sr)
            audioldm2_gen.unload_model()
            return f"{desc}, generation {secs:.1f} s ({args.steps} steps)"
        run("AudioLDM 2", t_audioldm2)

    if "melody" in args.only:
        def t_melody():
            from src import melody_gen
            hum = audio_utils.make_test_melody(32000)
            audio_utils.save_wav(OUT_DIR / "test_melody.wav", hum, 32000)
            wave, sr, secs = melody_gen.generate(hum, 32000, prompts.HUM_STYLE_EXAMPLES[1], args.duration, seed=0)
            desc = check_wave(wave, sr, 32000, args.duration)
            audio_utils.save_wav(OUT_DIR / "melody.wav", wave, sr, comment="AI-generated (MusicGen-Melody)")
            clips["melody"] = (wave, sr)
            melody_gen.unload_model()
            return f"{desc}, generation {secs:.1f} s"
        run("MusicGen-Melody", t_melody)

    if "clap" in args.only:
        def t_clap():
            from src import clap_embed
            test_clips = list(clips.values()) or [(audio_utils.make_test_melody(32000), 32000)]
            a = clap_embed.audio_embeddings(test_clips)
            t = clap_embed.text_embeddings([prompt] * len(test_clips))
            assert a.shape == (len(test_clips), 512), f"audio embedding shape {a.shape}"
            assert t.shape == (len(test_clips), 512), f"text embedding shape {t.shape}"
            assert np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-3), "audio embeddings not normalised"
            scores = ", ".join(f"{k}={float(s):.3f}" for k, s in zip(clips.keys() or ["test"], (a * t).sum(1)))
            return f"embeddings {a.shape}, CLAP scores: {scores}"
        run("CLAP", t_clap)

    if "ast" in args.only:
        def t_ast():
            from src import ast_labels
            test_clips = list(clips.values()) or [(audio_utils.make_test_melody(32000), 32000)]
            probs = ast_labels.label_distributions(test_clips)
            assert probs.shape == (len(test_clips), 527), f"shape {probs.shape}"
            assert np.allclose(probs.sum(1), 1, atol=1e-3)
            top = ast_labels.top_labels(probs[0], 3)
            ast_labels.unload_model()
            return f"distributions {probs.shape}, top labels of first clip: " + ", ".join(f"{n} {p:.2f}" for n, p in top)
        run("AST (for KL, optional)", t_ast)

    dev.unload_all_models()
    with open(OUT_DIR / "smoke_report.json", "w", encoding="utf-8") as f:
        json.dump({"device": dev.device_summary(), "duration_s": args.duration,
                   "audioldm2_steps": args.steps, "results": results}, f, indent=2)

    print("\n" + "=" * 70)
    for name, r in results.items():
        print(f"  {'PASS' if r['ok'] else 'FAIL'}  {name}")
    print("=" * 70)
    failed = [n for n, r in results.items() if not r["ok"]]
    if failed:
        print(f"Smoke test FAILED for: {', '.join(failed)}")
        sys.exit(1)
    print(f"Smoke test passed. Clips are in {OUT_DIR}")


if __name__ == "__main__":
    main()

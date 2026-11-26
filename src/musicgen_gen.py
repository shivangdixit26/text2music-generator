"""
musicgen_gen.py - Model A: MusicGen (autoregressive transformer), report section 2.2.

How MusicGen works (short version for the viva):
  1. The text prompt is encoded by a frozen T5 text encoder.
  2. A transformer decoder predicts EnCodec audio tokens one time step at a time
     (4 codebooks, 50 frames per second, "delay" interleaving), attending to the
     text through cross-attention.
  3. Tokens are sampled with top-k (k=250); classifier-free guidance (scale 3.0)
     mixes the conditional and unconditional predictions.
  4. The EnCodec decoder turns the tokens back into a 32 kHz waveform.

Usage:
    from src import musicgen_gen
    wave, sr, seconds = musicgen_gen.generate("Smooth jazz ...", duration_s=10, seed=0)
"""

import time

import numpy as np
import torch

import config
from src import device as dev
from src.audio_utils import peak_normalize

# Cached model (loaded the first time `generate` is called).
_processor = None
_model = None


def load_model():
    """Load the processor and model once and keep them in memory."""
    global _processor, _model
    if _model is None:
        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        dev.make_room_for("musicgen")
        _processor = AutoProcessor.from_pretrained(config.MUSICGEN_MODEL_ID)
        _model = MusicgenForConditionalGeneration.from_pretrained(
            config.MUSICGEN_MODEL_ID, torch_dtype=dev.get_dtype("musicgen")
        ).to(dev.get_device())
        _model.eval()
    return _processor, _model


def unload_model() -> None:
    """Remove the model from (GPU) memory."""
    global _processor, _model
    _processor, _model = None, None
    dev.free_memory()


def is_loaded() -> bool:
    return _model is not None


def sample_rate() -> int:
    """Output sample rate, read from the model config (32 kHz for MusicGen)."""
    _, model = load_model()
    return int(model.config.audio_encoder.sampling_rate)


def tokens_for(duration_s: float) -> int:
    """Number of audio-token steps for a clip: 50 per second (10 s = 500 tokens)."""
    return int(duration_s * config.MUSICGEN_FRAME_RATE)


def generate(prompt: str, duration_s: float = config.DURATION_DEFAULT_S, seed: int = 0):
    """
    Generate music from text with MusicGen.

    Returns (waveform float32 numpy array, sample_rate, seconds_taken).
    seconds_taken covers generation only - model loading is excluded.
    """
    processor, model = load_model()
    device = dev.get_device()
    dev.seed_everything(seed)

    inputs = processor(text=[prompt], padding=True, return_tensors="pt").to(device)

    dev.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        audio_values = model.generate(
            **inputs,
            do_sample=config.MUSICGEN_DO_SAMPLE,
            top_k=config.MUSICGEN_TOP_K,
            guidance_scale=config.MUSICGEN_GUIDANCE_SCALE,
            max_new_tokens=tokens_for(duration_s),
        )
    dev.synchronize()
    seconds = time.perf_counter() - start

    # audio_values has shape (batch, channels, samples); take the first clip, first channel.
    wave = audio_values[0, 0].float().cpu().numpy().astype(np.float32)
    sr = int(model.config.audio_encoder.sampling_rate)
    return peak_normalize(wave, config.OUTPUT_PEAK_DBFS), sr, seconds


dev.register_model("musicgen", unload_model, is_loaded)

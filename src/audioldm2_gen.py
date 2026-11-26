"""
audioldm2_gen.py - Model B: AudioLDM 2 (latent diffusion), report section 2.3.

How AudioLDM 2 works (short version for the viva):
  1. The prompt is encoded by CLAP and FLAN-T5. A GPT-2 model turns these
     embeddings into a "language of audio" (LOA) sequence of AudioMAE-style features.
  2. A diffusion U-Net starts from pure Gaussian noise in the VAE latent space
     and removes noise step by step (100 steps), conditioned on the LOA sequence
     through cross-attention. Classifier-free guidance (3.5) and a negative
     prompt steer it towards the text and away from "low quality, noise, distorted".
  3. The VAE decoder turns the clean latent into a mel-spectrogram.
  4. The HiFi-GAN vocoder (a GAN) turns the mel-spectrogram into a 16 kHz waveform.

Usage:
    from src import audioldm2_gen
    wave, sr, seconds = audioldm2_gen.generate("Smooth jazz ...", duration_s=10, seed=0)
"""

import inspect
import time

import numpy as np
import torch

import config
from src import device as dev
from src.audio_utils import peak_normalize

_pipe = None


def load_model():
    """Load the AudioLDM 2 pipeline once (float16 on CUDA, float32 elsewhere)."""
    global _pipe
    if _pipe is None:
        from diffusers import AudioLDM2Pipeline
        from transformers import GPT2LMHeadModel

        dev.make_room_for("audioldm2")
        dtype = dev.get_dtype("audioldm2")
        # Version fix: the checkpoint stores its GPT-2 as `GPT2Model`. Since transformers
        # 4.50, GPT2Model no longer has the generation helpers that the pipeline's
        # "language of audio" loop calls (_update_model_kwargs_for_generation).
        # GPT2LMHeadModel is the same GPT-2 weights plus a tied output head, and it does
        # have them - so we load it ourselves and hand it to the pipeline.
        language_model = GPT2LMHeadModel.from_pretrained(
            config.AUDIOLDM2_MODEL_ID, subfolder="language_model", torch_dtype=dtype)
        _pipe = AudioLDM2Pipeline.from_pretrained(
            config.AUDIOLDM2_MODEL_ID, language_model=language_model, torch_dtype=dtype
        ).to(dev.get_device())
        _pipe.set_progress_bar_config(desc="AudioLDM 2 denoising")
    return _pipe


def unload_model() -> None:
    """Remove the pipeline from (GPU) memory."""
    global _pipe
    _pipe = None
    dev.free_memory()


def is_loaded() -> bool:
    return _pipe is not None


def _make_generator(seed: int) -> torch.Generator:
    """A seeded random generator for the diffusion noise (CPU generator on Apple MPS)."""
    device = dev.get_device()
    gen_device = "cpu" if device == "mps" else device
    return torch.Generator(device=gen_device).manual_seed(int(seed))


def generate(prompt: str, duration_s: float = config.DURATION_DEFAULT_S, seed: int = 0,
             num_inference_steps: int = None, step_callback=None):
    """
    Generate music from text with AudioLDM 2.

    Returns (waveform float32 numpy array, sample_rate, seconds_taken).
    seconds_taken covers generation only - model loading is excluded.
    `num_inference_steps` defaults to 100 (or the fast-mode value).
    `step_callback(step, total)` is called after each denoising step (used for the app's progress bar).
    """
    pipe = load_model()
    steps = int(num_inference_steps or config.audioldm2_steps())
    dev.seed_everything(seed)
    generator = _make_generator(seed)

    extra = {}
    if step_callback is not None:
        # Report progress after every denoising step. Diffusers offers either the
        # new `callback_on_step_end` or the older `callback` argument.
        params = inspect.signature(pipe.__call__).parameters
        if "callback_on_step_end" in params:
            def _on_step_end(pipeline, step, timestep, callback_kwargs):
                step_callback(step + 1, steps)
                return callback_kwargs
            extra["callback_on_step_end"] = _on_step_end
        elif "callback" in params:
            extra["callback"] = lambda step, timestep, latents: step_callback(step + 1, steps)
            extra["callback_steps"] = 1

    dev.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        result = pipe(
            prompt,
            negative_prompt=config.AUDIOLDM2_NEGATIVE_PROMPT,
            num_inference_steps=steps,
            guidance_scale=config.AUDIOLDM2_GUIDANCE_SCALE,
            audio_length_in_s=float(duration_s),
            generator=generator,
            **extra,
        )
    dev.synchronize()
    seconds = time.perf_counter() - start

    wave = np.asarray(result.audios[0], dtype=np.float32)
    return peak_normalize(wave, config.OUTPUT_PEAK_DBFS), config.AUDIOLDM2_SAMPLE_RATE, seconds


dev.register_model("audioldm2", unload_model, is_loaded)

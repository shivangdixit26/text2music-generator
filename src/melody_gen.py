"""
melody_gen.py - Hum-to-music with MusicGen-Melody (report section 2.2 and Step 4).

MusicGen-Melody is MusicGen with one extra condition: the chromagram
(12 pitch classes over time) of a reference melody. The processor computes
the chromagram from the hummed audio; the model then writes new music that
follows those pitches, in the style described by the text prompt.

Usage:
    from src import melody_gen
    wave, sr, seconds = melody_gen.generate(hum_wave, hum_sr,
                                            "Epic orchestral film score with strings and brass",
                                            duration_s=10, seed=0)
"""

import time

import librosa
import numpy as np
import torch

import config
from src import device as dev
from src.audio_utils import peak_normalize, resample, rms_normalize, to_mono

_processor = None
_model = None


def load_model():
    """Load MusicGen-Melody once (float16 on CUDA, float32 elsewhere)."""
    global _processor, _model
    if _model is None:
        from transformers import MusicgenMelodyForConditionalGeneration, MusicgenMelodyProcessor

        dev.make_room_for("melody")
        _processor = MusicgenMelodyProcessor.from_pretrained(config.MELODY_MODEL_ID)
        _model = MusicgenMelodyForConditionalGeneration.from_pretrained(
            config.MELODY_MODEL_ID, torch_dtype=dev.get_dtype("melody")
        ).to(dev.get_device())
        _model.eval()
    return _processor, _model


def unload_model() -> None:
    global _processor, _model
    _processor, _model = None, None
    dev.free_memory()


def is_loaded() -> bool:
    return _model is not None


def prepare_melody(melody_wave: np.ndarray, melody_sr: int, duration_s: float) -> np.ndarray:
    """
    Clean up a hummed recording before it is used as the melody condition:
      1. mono, resampled to 32 kHz;
      2. silence at the start and end is trimmed;
      3. cut to the output duration (and never more than 30 s);
      4. loudness normalised (RMS -20 dBFS, peak below -1 dBFS).
    A melody shorter than the output is fine: the model repeats its chroma.
    """
    wave = resample(to_mono(melody_wave), melody_sr, config.MELODY_INPUT_SAMPLE_RATE)
    wave, _ = librosa.effects.trim(wave, top_db=35)
    sr = config.MELODY_INPUT_SAMPLE_RATE
    if len(wave) < config.MELODY_MIN_INPUT_S * sr:
        raise ValueError("The melody is shorter than 1 second (after removing silence). "
                         "Please hum for a few seconds.")
    max_len = int(min(duration_s, config.MELODY_MAX_INPUT_S) * sr)
    wave = wave[:max_len]
    return rms_normalize(wave, target_dbfs=-20.0, max_peak_dbfs=-1.0)


def generate(melody_wave: np.ndarray, melody_sr: int, style_prompt: str,
             duration_s: float = config.DURATION_DEFAULT_S, seed: int = 0):
    """
    Turn a hummed melody + a text style into a full arrangement.

    Returns (waveform float32 numpy array, sample_rate, seconds_taken).
    Same sampling settings as MusicGen: top-k 250, guidance 3.0, 50 tokens/s.
    """
    processor, model = load_model()
    device = dev.get_device()
    dtype = dev.get_dtype("melody")
    melody = prepare_melody(melody_wave, melody_sr, duration_s)
    dev.seed_everything(seed)

    inputs = processor(audio=melody, sampling_rate=config.MELODY_INPUT_SAMPLE_RATE,
                       text=[style_prompt], padding=True, return_tensors="pt")
    # Move to the GPU; floating-point inputs (the chromagram) must match the model's dtype.
    inputs = {k: (v.to(device, dtype) if torch.is_floating_point(v) else v.to(device))
              for k, v in inputs.items()}

    dev.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        audio_values = model.generate(
            **inputs,
            do_sample=config.MUSICGEN_DO_SAMPLE,
            top_k=config.MUSICGEN_TOP_K,
            guidance_scale=config.MUSICGEN_GUIDANCE_SCALE,
            max_new_tokens=int(duration_s * config.MUSICGEN_FRAME_RATE),
        )
    dev.synchronize()
    seconds = time.perf_counter() - start

    wave = audio_values[0, 0].float().cpu().numpy().astype(np.float32)
    sr = int(model.config.audio_encoder.sampling_rate)
    return peak_normalize(wave, config.OUTPUT_PEAK_DBFS), sr, seconds


def prepared_melody_for_display(melody_wave: np.ndarray, melody_sr: int, duration_s: float):
    """The exact melody the model sees (after cleaning), for the chromagram plot."""
    return prepare_melody(melody_wave, melody_sr, duration_s), config.MELODY_INPUT_SAMPLE_RATE


dev.register_model("melody", unload_model, is_loaded)

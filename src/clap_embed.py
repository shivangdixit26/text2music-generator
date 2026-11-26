"""
clap_embed.py - CLAP audio and text embeddings (report section 2.5 (c) and Step 3).

CLAP (Contrastive Language-Audio Pretraining) maps text and audio into the
same 512-dimensional space, like CLIP does for images and text. A matching
caption and clip end up pointing in a similar direction, so their cosine
similarity is high.

  * audio is resampled to 48 kHz (what CLAP was trained on);
  * CLAP looks at 10 seconds at a time. Longer clips are cut into 10-s windows
    and the window embeddings are averaged (deterministic, unlike random cropping);
  * every embedding is L2-normalised, so a dot product = cosine similarity.
"""

import numpy as np
import torch

import config
from src import device as dev
from src.audio_utils import resample, to_mono

_processor = None
_model = None


def load_model():
    """Load the CLAP model and processor once."""
    global _processor, _model
    if _model is None:
        from transformers import ClapModel, ClapProcessor

        dev.make_room_for("clap")
        _processor = ClapProcessor.from_pretrained(config.CLAP_MODEL_ID)
        _model = ClapModel.from_pretrained(config.CLAP_MODEL_ID, torch_dtype=torch.float32)
        _model = _model.to(dev.get_device()).eval()
    return _processor, _model


def unload_model() -> None:
    global _processor, _model
    _processor, _model = None, None
    dev.free_memory()


def is_loaded() -> bool:
    return _model is not None


def _as_tensor(output) -> torch.Tensor:
    """get_*_features returns a tensor in most versions, an output object in some."""
    if isinstance(output, torch.Tensor):
        return output
    for name in ("pooler_output", "audio_embeds", "text_embeds"):
        if getattr(output, name, None) is not None:
            return getattr(output, name)
    return output[0]


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def _windows(wave_48k: np.ndarray) -> list:
    """Cut a 48 kHz clip into 10-s windows. A last piece shorter than 2 s is dropped."""
    win = int(config.CLAP_WINDOW_S * config.CLAP_SAMPLE_RATE)
    if len(wave_48k) <= win:
        return [wave_48k]
    pieces = [wave_48k[i:i + win] for i in range(0, len(wave_48k), win)]
    if len(pieces) > 1 and len(pieces[-1]) < 2 * config.CLAP_SAMPLE_RATE:
        pieces = pieces[:-1]
    return pieces


def audio_embeddings(clips, batch_size: int = 8) -> np.ndarray:
    """
    CLAP audio embeddings for a list of (wave, sample_rate) pairs.
    Returns an (N, 512) array, each row L2-normalised.
    """
    processor, model = load_model()
    device = dev.get_device()

    # Every clip becomes one or more 10-s windows; remember which clip owns each window.
    windows, owners = [], []
    for index, (wave, sr) in enumerate(clips):
        wave_48k = resample(to_mono(wave), sr, config.CLAP_SAMPLE_RATE)
        for piece in _windows(wave_48k):
            windows.append(piece.astype(np.float32))
            owners.append(index)

    window_embs = []
    for start in range(0, len(windows), batch_size):
        batch = windows[start:start + batch_size]
        inputs = processor.feature_extractor(batch, sampling_rate=config.CLAP_SAMPLE_RATE,
                                             return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            emb = _as_tensor(model.get_audio_features(**inputs))
        window_embs.append(emb.float().cpu().numpy())
    window_embs = _l2_normalize(np.concatenate(window_embs, axis=0))

    # Average the windows of each clip, then normalise again.
    owners = np.asarray(owners)
    clip_embs = np.stack([window_embs[owners == i].mean(axis=0) for i in range(len(clips))])
    return _l2_normalize(clip_embs).astype(np.float32)


def text_embeddings(texts) -> np.ndarray:
    """CLAP text embeddings for a list of strings. Returns (N, 512), L2-normalised."""
    processor, model = load_model()
    inputs = processor.tokenizer(list(texts), padding=True, truncation=True, return_tensors="pt")
    inputs = {k: v.to(dev.get_device()) for k, v in inputs.items()}
    with torch.inference_mode():
        emb = _as_tensor(model.get_text_features(**inputs))
    return _l2_normalize(emb.float().cpu().numpy()).astype(np.float32)


def clap_score(wave: np.ndarray, sr: int, prompt: str) -> float:
    """CLAP score of one clip: cosine similarity between its audio and its prompt."""
    a = audio_embeddings([(wave, sr)])
    t = text_embeddings([prompt])
    return float((a * t).sum())


dev.register_model("clap", unload_model, is_loaded)

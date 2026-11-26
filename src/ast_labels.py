"""
ast_labels.py - AudioSet label distributions for the KL divergence metric.

Report section 2.5 (b): "A pretrained audio classifier predicts sound-event
labels for each real clip and for the generated music ... The KL divergence
between the two label distributions measures whether the generated music
contains the same kinds of sounds as the reference."

The papers use the PaSST classifier. Here we use the Audio Spectrogram
Transformer (AST) fine-tuned on AudioSet (527 classes), which is available in
Hugging Face Transformers. The class probabilities come from a softmax over
the classifier's logits.
"""

import numpy as np
import torch

import config
from src import device as dev
from src.audio_utils import resample, to_mono

_extractor = None
_model = None


def load_model():
    global _extractor, _model
    if _model is None:
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        dev.make_room_for("ast")
        _extractor = ASTFeatureExtractor.from_pretrained(config.AST_MODEL_ID)
        _model = ASTForAudioClassification.from_pretrained(config.AST_MODEL_ID)
        _model = _model.to(dev.get_device()).eval()
    return _extractor, _model


def unload_model() -> None:
    global _extractor, _model
    _extractor, _model = None, None
    dev.free_memory()


def is_loaded() -> bool:
    return _model is not None


def label_distributions(clips, batch_size: int = 8) -> np.ndarray:
    """
    For each (wave, sr) clip, return a probability distribution over the 527
    AudioSet classes. Shape (N, 527); every row sums to 1.
    """
    extractor, model = load_model()
    waves = [resample(to_mono(w), sr, config.AST_SAMPLE_RATE) for w, sr in clips]
    out = []
    for start in range(0, len(waves), batch_size):
        batch = waves[start:start + batch_size]
        inputs = extractor(batch, sampling_rate=config.AST_SAMPLE_RATE, return_tensors="pt")
        inputs = {k: v.to(dev.get_device()) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
        out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0)


def top_labels(probs: np.ndarray, k: int = 5) -> list:
    """Names of the k most likely AudioSet classes for one distribution."""
    _, model = load_model()
    ids = np.argsort(probs)[::-1][:k]
    return [(model.config.id2label[int(i)], float(probs[i])) for i in ids]


dev.register_model("ast", unload_model, is_loaded)

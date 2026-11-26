"""
audio_utils.py - everything to do with audio files and audio pictures.

  * load any format (wav / mp3 / m4a / ogg / webm): librosa first, ffmpeg as fallback
  * convert to mono, resample, normalise loudness, save as WAV
  * mel-spectrogram, chromagram and spectrum plots for the app and the figures
  * a synthetic "hummed" test melody, used when no real recording is available
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import librosa
import librosa.display
import numpy as np
import scipy.signal
import soundfile as sf

from src.plot_style import AXIS, INK_SECONDARY, MODEL_COLORS, plt, style_axes

# --------------------------------------------------------------------------
# Basic conversions
# --------------------------------------------------------------------------


def to_mono(wave: np.ndarray) -> np.ndarray:
    """
    Average all channels into one. Works for (samples,), (samples, channels)
    and (channels, samples) arrays.
    """
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim == 1:
        return wave
    # The channel axis is the short one (2 for stereo).
    channel_axis = 0 if wave.shape[0] < wave.shape[1] else 1
    return wave.mean(axis=channel_axis).astype(np.float32)


def resample(wave: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Change the sample rate (high-quality resampler from librosa / soxr)."""
    if orig_sr == target_sr:
        return wave.astype(np.float32)
    return librosa.resample(wave.astype(np.float32), orig_sr=orig_sr, target_sr=target_sr)


def peak_normalize(wave: np.ndarray, peak_dbfs: float = -1.0) -> np.ndarray:
    """Scale so the loudest sample sits at `peak_dbfs` (e.g. -1 dBFS = 0.891)."""
    wave = np.nan_to_num(np.asarray(wave, dtype=np.float32))
    peak = float(np.max(np.abs(wave))) if wave.size else 0.0
    if peak < 1e-8:          # silent clip: nothing to scale
        return wave
    return (wave * (10 ** (peak_dbfs / 20) / peak)).astype(np.float32)


def rms_normalize(wave: np.ndarray, target_dbfs: float = -20.0, max_peak_dbfs: float = -1.0) -> np.ndarray:
    """
    Make the average loudness (RMS) equal to `target_dbfs`, then make sure the
    peak does not go above `max_peak_dbfs`. Used for hummed input melodies,
    which can be very quiet or very loud depending on the phone.
    """
    wave = np.nan_to_num(np.asarray(wave, dtype=np.float32))
    rms = float(np.sqrt(np.mean(wave**2))) if wave.size else 0.0
    if rms < 1e-8:
        return wave
    wave = wave * (10 ** (target_dbfs / 20) / rms)
    peak = float(np.max(np.abs(wave)))
    limit = 10 ** (max_peak_dbfs / 20)
    if peak > limit:
        wave = wave * (limit / peak)
    return wave.astype(np.float32)


def duration_s(wave: np.ndarray, sr: int) -> float:
    """Length of a clip in seconds."""
    return len(wave) / float(sr)


# --------------------------------------------------------------------------
# Loading and saving
# --------------------------------------------------------------------------


def _ffmpeg_path() -> str:
    """Find an ffmpeg program: the system one, or the copy bundled with imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as error:  # pragma: no cover - only when nothing is installed
        raise RuntimeError("ffmpeg not found. Install ffmpeg or `pip install imageio-ffmpeg`.") from error


def _load_with_ffmpeg(path: str):
    """Decode any file ffmpeg understands into a temporary mono WAV, then read it."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "decoded.wav"
        cmd = [_ffmpeg_path(), "-y", "-loglevel", "error", "-i", str(path), "-ac", "1", str(out)]
        subprocess.run(cmd, check=True)
        wave, sr = sf.read(str(out), dtype="float32")
    return to_mono(wave), int(sr)


def load_audio(path, target_sr: int = None, mono: bool = True):
    """
    Load an audio file of any common format.

    Returns (wave, sample_rate). The wave is float32 in [-1, 1], mono by default,
    resampled to `target_sr` if one is given. `path` may also be an open
    file-like object (e.g. io.BytesIO with MP3 bytes).
    """
    is_file_object = hasattr(path, "read")
    if not is_file_object:
        path = str(path)
    try:
        wave, sr = librosa.load(path, sr=None, mono=mono)
    except Exception:
        if is_file_object:
            raise
        # librosa could not decode it (e.g. .m4a / .webm without a backend) -> ffmpeg
        wave, sr = _load_with_ffmpeg(path)
    if mono:
        wave = to_mono(wave)
    if target_sr is not None and sr != target_sr:
        wave = resample(wave, sr, target_sr)
        sr = target_sr
    return wave.astype(np.float32), int(sr)


def save_wav(path, wave: np.ndarray, sr: int, comment: str = None) -> Path:
    """
    Save a mono clip as 16-bit WAV. `comment` is written into the file's
    metadata; we use it to mark every output as AI-generated.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wave = np.clip(np.nan_to_num(np.asarray(wave, dtype=np.float32)), -1.0, 1.0)
    with sf.SoundFile(str(path), "w", samplerate=int(sr), channels=1, subtype="PCM_16", format="WAV") as f:
        if comment:
            f.comment = comment
            f.software = "text2music (Gen AI mini project)"
        f.write(wave)
    return path


# --------------------------------------------------------------------------
# Analysis helpers
# --------------------------------------------------------------------------


def average_spectrum_db(wave: np.ndarray, sr: int, n_fft: int = 4096):
    """Average power spectrum (Welch method). Returns (frequencies_hz, power_db)."""
    freqs, psd = scipy.signal.welch(wave, fs=sr, nperseg=min(n_fft, len(wave)))
    return freqs, 10 * np.log10(psd + 1e-12)


def energy_fraction_above(wave: np.ndarray, sr: int, cutoff_hz: float = 8000.0) -> float:
    """
    Fraction (0-1) of the clip's spectral energy above `cutoff_hz`.
    For a 16 kHz clip the answer is ~0 for 8 kHz, because 8 kHz is its Nyquist limit.
    """
    freqs, psd = scipy.signal.welch(wave, fs=sr, nperseg=min(4096, len(wave)))
    total = float(psd.sum())
    if total <= 0:
        return 0.0
    return float(psd[freqs > cutoff_hz].sum() / total)


def compute_chroma(wave: np.ndarray, sr: int, hop_length: int = 1024) -> np.ndarray:
    """
    Chromagram: for every time frame, how strong each of the 12 pitch classes
    (C, C#, D, ... B) is. This is the same kind of feature MusicGen-Melody
    uses as its melody condition. Shape (12, frames), values 0-1.
    """
    y = resample(wave, sr, 22050)
    return librosa.feature.chroma_cqt(y=y, sr=22050, hop_length=hop_length)


def chroma_correlation(wave_a: np.ndarray, sr_a: int, wave_b: np.ndarray, sr_b: int) -> float:
    """
    How similar the pitch content of two clips is, frame by frame.

    For each time frame we take the 12 chroma values of both clips and compute
    their Pearson correlation, then average over frames.
    1 = same notes at the same time, ~0 = unrelated.
    """
    ca, cb = compute_chroma(wave_a, sr_a), compute_chroma(wave_b, sr_b)
    n = min(ca.shape[1], cb.shape[1])
    ca, cb = ca[:, :n], cb[:, :n]
    ca = ca - ca.mean(axis=0, keepdims=True)
    cb = cb - cb.mean(axis=0, keepdims=True)
    denom = np.linalg.norm(ca, axis=0) * np.linalg.norm(cb, axis=0)
    valid = denom > 1e-8
    if not np.any(valid):
        return 0.0
    corr = (ca * cb).sum(axis=0)[valid] / denom[valid]
    return float(corr.mean())


# --------------------------------------------------------------------------
# Plots (each returns a matplotlib Figure; Gradio's gr.Plot can show it)
# --------------------------------------------------------------------------


def plot_mel_spectrogram(wave: np.ndarray, sr: int, title: str = "Mel-spectrogram", display_sr: int = 32000):
    """
    Mel-spectrogram of a clip. Both models are drawn on the SAME frequency axis
    (0-16 kHz): the clip is resampled to 32 kHz for display only. AudioLDM 2's
    16 kHz output therefore shows an empty band above 8 kHz - its Nyquist limit
    (report section 4.4).
    """
    y = resample(wave, sr, display_sr)
    mel = librosa.feature.melspectrogram(y=y, sr=display_sr, n_fft=2048, hop_length=512,
                                         n_mels=128, fmax=display_sr / 2)
    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    img = librosa.display.specshow(mel_db, sr=display_sr, hop_length=512, x_axis="time",
                                   y_axis="mel", fmax=display_sr / 2, ax=ax, cmap="magma")
    ax.axhline(8000, color="#ffffff", linewidth=1.0, alpha=0.8)
    ax.text(0.01, 8000, " 8 kHz", color="#ffffff", fontsize=8, va="bottom",
            transform=ax.get_yaxis_transform())
    ax.set_title(f"{title}  (native rate {sr // 1000} kHz)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.01)
    cbar.ax.tick_params(labelsize=8, colors=INK_SECONDARY)
    cbar.outline.set_edgecolor(AXIS)
    fig.tight_layout()
    return fig


def plot_chromagram(wave: np.ndarray, sr: int, title: str = "Chromagram"):
    """Chromagram picture: pitch class (C..B) against time. Darker = stronger."""
    chroma = compute_chroma(wave, sr)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    img = librosa.display.specshow(chroma, sr=22050, hop_length=1024, x_axis="time",
                                   y_axis="chroma", ax=ax, cmap="Blues", vmin=0, vmax=1)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pitch class")
    cbar = fig.colorbar(img, ax=ax, pad=0.01)
    cbar.ax.tick_params(labelsize=8, colors=INK_SECONDARY)
    cbar.outline.set_edgecolor(AXIS)
    fig.tight_layout()
    return fig


def plot_spectrum_comparison(clips: dict, title: str = "Average spectrum: energy above 8 kHz"):
    """
    Compare the average spectrum of clips from different models (report section 4.4).

    `clips` maps a model key ('musicgen', 'audioldm2', ...) to (wave, sr, label).
    Each curve is scaled so its own maximum is 0 dB, so loudness differences
    do not matter - only the SHAPE of the spectrum.
    """
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.axvspan(8000, 16000, color="#efefef", zorder=0)
    ax.text(12000, 0.97, "8-16 kHz band\n(cymbals, hi-hats, 'air')", ha="center", va="top",
            fontsize=8.5, color=INK_SECONDARY, transform=ax.get_xaxis_transform())
    for key, (wave, sr, label) in clips.items():
        freqs, power_db = average_spectrum_db(wave, sr)
        power_db = power_db - power_db.max()
        share = 100 * energy_fraction_above(wave, sr, 8000)
        ax.plot(freqs, power_db, color=MODEL_COLORS.get(key, "#666666"),
                label=f"{label} - {sr // 1000} kHz, {share:.1f}% energy above 8 kHz")
    ax.axvline(8000, color=AXIS, linewidth=1.0)
    ax.set_xlim(0, 16000)
    ax.set_ylim(-110, 5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (dB, 0 = peak)")
    ax.set_title(title)
    style_axes(ax, "y")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Test melody
# --------------------------------------------------------------------------

# "Ode to Joy" (Beethoven, 1824 - public domain), first phrase, as MIDI note numbers.
# (note, beats): E E F G | G F E D | C C D E | E. D D
_ODE_TO_JOY = [(64, 1), (64, 1), (65, 1), (67, 1), (67, 1), (65, 1), (64, 1), (62, 1),
               (60, 1), (60, 1), (62, 1), (64, 1), (64, 1.5), (62, 0.5), (62, 2)]


def make_test_melody(sr: int = 32000, bpm: float = 96.0) -> np.ndarray:
    """
    Synthesise a hum-like version of a simple public-domain tune (~10 s).

    Each note is a sine wave plus two weak harmonics, with gentle vibrato and a
    soft attack/release, so it sounds roughly like a person humming.
    """
    beat_s = 60.0 / bpm
    pieces = []
    for midi, beats in _ODE_TO_JOY:
        n = int(beats * beat_s * sr)
        t = np.arange(n) / sr
        f0 = 440.0 * 2 ** ((midi - 69) / 12)
        vibrato = 1 + 0.004 * np.sin(2 * np.pi * 5.0 * t)
        phase = 2 * np.pi * np.cumsum(f0 * vibrato) / sr
        tone = np.sin(phase) + 0.3 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase)
        envelope = np.minimum(1.0, t / 0.04) * np.minimum(1.0, (t[::-1]) / 0.08)
        pieces.append(tone * envelope)
    wave = np.concatenate(pieces)
    rng = np.random.default_rng(0)
    wave = wave + 0.003 * rng.standard_normal(len(wave))   # a little breath noise
    return peak_normalize(wave.astype(np.float32), -3.0)

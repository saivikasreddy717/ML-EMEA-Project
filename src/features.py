from __future__ import annotations
import numpy as np
import librosa

TARGET_SR = 8000


def preprocess_audio(y: np.ndarray, sr: int, target_sr: int = TARGET_SR, trim: bool = True) -> tuple[np.ndarray, int]:
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    if trim:
        y, _ = librosa.effects.trim(y, top_db=30)
    y = librosa.util.normalize(y)
    return y, target_sr


def add_white_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Add white Gaussian noise to achieve a target SNR in dB.
    The input y is assumed to be normalized to [-1, 1].
    """
    if snr_db is None:
        return y
    if rng is None:
        rng = np.random.default_rng()
    # signal power
    power_signal = float(np.mean(y ** 2) + 1e-12)
    power_noise = power_signal / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(power_noise), size=y.shape).astype(y.dtype)
    y_noisy = y + noise
    return y_noisy


def extract_features(y: np.ndarray, sr: int, n_mfcc: int = 40) -> np.ndarray:
    """
    Returns a fixed-length feature vector by aggregating stats over time:
    [mean(MFCCs), std(MFCCs)] -> 2 * n_mfcc dims.
    """
    # For 8 kHz, keep windows small to keep latency low
    n_fft = 512
    hop_length = 128
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    feat_mean = np.mean(mfcc, axis=1)
    feat_std = np.std(mfcc, axis=1)
    feat = np.concatenate([feat_mean, feat_std], axis=0).astype(np.float32)
    return feat


def features_from_path(path: str) -> np.ndarray:
    y, sr = librosa.load(path, sr=None, mono=True)
    y, sr = preprocess_audio(y, sr)
    return extract_features(y, sr)

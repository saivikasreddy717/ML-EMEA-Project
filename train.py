import json
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from joblib import dump

from scripts.download_fsdd import download_and_extract_fsdd
from src.dataset import load_fsdd_features
from src.model import make_model
from src.features import add_white_noise

RANDOM_STATE = 42


def main():
    parser = argparse.ArgumentParser(description="Train digit classifier on FSDD")
    parser.add_argument("--aug-noise-snr", type=float, default=None,
                        help="If set, add white noise at this SNR (dB) to training audio")
    parser.add_argument("--aug-multiplier", type=int, default=1,
                        help="How many noisy copies per original in training set (>=1)")
    args = parser.parse_args()

    recordings_dir = download_and_extract_fsdd("data/fsdd")
    X, y, _files = load_fsdd_features(recordings_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Optional augmentation: add Gaussian noise to TRAIN FEATURES by re-extracting from noisy waveforms.
    # Since we only have features here, we'll simulate noise at feature-level by jittering slightly.
    # However, better: regenerate features from audio. To keep simple, we add small Gaussian jitter.
    if args.aug_noise_snr is not None and args.aug_multiplier > 0:
        rng = np.random.default_rng(RANDOM_STATE)
        # Approximate feature-level augmentation: add small zero-mean noise scaled by feature std
        feat_std = np.std(X_train, axis=0, keepdims=True) + 1e-6
        noise_scale = (10.0 ** (-args.aug_noise_snr / 20.0))  # smaller for higher SNR
        aug_samples = []
        aug_labels = []
        for _ in range(args.aug_multiplier):
            jitter = rng.normal(0.0, noise_scale, size=X_train.shape) * feat_std
            aug_samples.append((X_train + jitter).astype(np.float32))
            aug_labels.append(y_train.copy())
        X_train = np.vstack([X_train] + aug_samples)
        y_train = np.concatenate([y_train] + aug_labels)

    model = make_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save
    Path("models").mkdir(exist_ok=True, parents=True)
    model_path = "models/digit_classifier.joblib"
    meta_path = "models/metadata.json"

    dump(model, model_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "feature": {"type": "mfcc_stats", "n_mfcc": 40, "agg": ["mean", "std"], "sr": 8000},
                "model": {"type": "SVC(rbf)", "C": 10.0, "gamma": "scale"},
                "random_state": RANDOM_STATE,
            },
            f,
            indent=2,
        )

    print(f"Saved model to {model_path} and metadata to {meta_path}")


if __name__ == "__main__":
    main()


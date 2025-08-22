import argparse
from joblib import load
import numpy as np
from src.features import features_from_path


def main():
    parser = argparse.ArgumentParser(description="Predict digit from WAV file")
    parser.add_argument("wav_path", type=str, help="Path to WAV file")
    parser.add_argument("--model", type=str, default="models/digit_classifier.joblib")
    args = parser.parse_args()

    model = load(args.model)
    x = features_from_path(args.wav_path).reshape(1, -1)
    pred = model.predict(x)[0]
    prob = None
    if hasattr(model[-1], "predict_proba"):
        prob = model.predict_proba(x)[0]
        print(f"Predicted: {int(pred)} | Prob: {prob[int(pred)]:.3f} | All: {np.round(prob, 3)}")
    else:
        print(f"Predicted: {int(pred)}")


if __name__ == "__main__":
    main()


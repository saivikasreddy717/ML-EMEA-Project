import argparse
import numpy as np
import sounddevice as sd
from joblib import load
from src.features import preprocess_audio, extract_features


def record(seconds: float = 1.2, samplerate: int = 8000) -> np.ndarray:
    print(f"Recording {seconds}s… Speak a digit (0-9)")
    audio = sd.rec(int(seconds * samplerate), samplerate=samplerate, channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0]


def main():
    parser = argparse.ArgumentParser(description="Live microphone digit demo")
    parser.add_argument("--seconds", type=float, default=1.2)
    parser.add_argument("--samplerate", type=int, default=8000)
    parser.add_argument("--model", type=str, default="models/digit_classifier.joblib")
    args = parser.parse_args()

    model = load(args.model)

    while True:
        y = record(args.seconds, args.samplerate)
        y, sr = preprocess_audio(y, args.samplerate, target_sr=8000, trim=False)
        if len(y) < 800:
            print("Too quiet/short, try again.")
            continue
        x = extract_features(y, sr).reshape(1, -1)
        pred = model.predict(x)[0]
        if hasattr(model[-1], "predict_proba"):
            prob_all = model.predict_proba(x)[0]
            conf = float(prob_all[int(pred)])
            if conf < 0.5:
                print(f"=> Low confidence ({conf:.2f}). Try again.")
                continue
            print(f"=> Predicted: {int(pred)} (p={conf:.2f})")
        else:
            print(f"=> Predicted: {int(pred)}")


        try:
            cmd = input("Press Enter to record again, or 'q' to quit: ").strip().lower()
        except EOFError:
            cmd = "q"
        if cmd == "q":
            break


if __name__ == "__main__":
    main()


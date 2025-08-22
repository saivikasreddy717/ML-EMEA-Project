from __future__ import annotations
from pathlib import Path
from typing import List, Tuple
import numpy as np
from tqdm import tqdm
from .features import features_from_path


def list_fsdd(recordings_dir: str = "data/fsdd/recordings") -> list[str]:
    p = Path(recordings_dir)
    if not p.exists():
        raise FileNotFoundError(f"Recordings not found at {p}. Run scripts/download_fsdd.py first.")
    return sorted(str(x) for x in p.glob("*.wav"))


def label_from_filename(fname: str) -> int:
    # FSDD filenames: "{digit}_{speaker}_{index}.wav"
    return int(Path(fname).stem.split("_")[0])


def load_fsdd_features(recordings_dir: str = "data/fsdd/recordings") -> Tuple[np.ndarray, np.ndarray, List[str]]:
    files = list_fsdd(recordings_dir)
    X, y = [], []
    for f in tqdm(files, desc="Extracting features"):
        X.append(features_from_path(f))
        y.append(label_from_filename(f))
    return np.stack(X), np.array(y, dtype=np.int64), files

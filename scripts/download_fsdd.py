import io
import os
import zipfile
import urllib.request
from pathlib import Path

FSDD_ZIP_URL = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip"


def download_and_extract_fsdd(target_root: str = "data/fsdd") -> str:
    """Downloads FSDD from GitHub and extracts recordings to data/fsdd/recordings."""
    target_root = Path(target_root)
    recordings_dir = target_root / "recordings"
    if recordings_dir.exists() and any(recordings_dir.glob("*.wav")):
        print(f"FSDD already present at {recordings_dir}")
        return str(recordings_dir)

    target_root.mkdir(parents=True, exist_ok=True)
    print("Downloading FSDD zip...")
    with urllib.request.urlopen(FSDD_ZIP_URL) as resp:
        data = resp.read()

    print("Extracting...")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(target_root)

    # move recordings up: data/fsdd/free-spoken-digit-dataset-master/recordings -> data/fsdd/recordings
    src = next(target_root.glob("free-spoken-digit-dataset-*/recordings"))
    recordings_dir.mkdir(exist_ok=True)
    for wav in src.glob("*.wav"):
        dst = recordings_dir / wav.name
        if not dst.exists():
            wav.replace(dst)

    # cleanup
    for d in target_root.glob("free-spoken-digit-dataset-*"):
        if d.is_dir():
            for p in d.rglob("*"):
                try:
                    if p.is_file():
                        p.unlink()
                except Exception:
                    pass
            try:
                d.rmdir()
            except Exception:
                pass

    print(f"FSDD ready at {recordings_dir}")
    return str(recordings_dir)


if __name__ == "__main__":
    download_and_extract_fsdd()

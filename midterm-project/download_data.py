"""Download the EMSCAD fake job postings dataset (CC0) from a Hugging Face mirror."""

from __future__ import annotations

import urllib.request
from pathlib import Path

DATA_URL = (
    "https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction"
    "/resolve/main/fake_job_postings.csv"
)
DATA_PATH = Path(__file__).with_name("data") / "fake_job_postings.csv"


def download(force: bool = False) -> Path:
    if DATA_PATH.exists() and not force:
        print(f"Already downloaded: {DATA_PATH}")
        return DATA_PATH
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {DATA_URL}")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    print(f"Saved to {DATA_PATH} ({DATA_PATH.stat().st_size / 1e6:.1f} MB)")
    return DATA_PATH


if __name__ == "__main__":
    download()

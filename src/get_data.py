"""Stage 0: fetch the raw r/Egypt dumps into data/raw/ (only if they are missing), with SHA-256 checks.

The two files live in this repository's own Git LFS storage (first commit, 96bcbb0); GitHub serves them at
media.githubusercontent.com. About 237 MB in total. Already-present files are verified, not re-downloaded.

  python -m src.get_data
"""
from __future__ import annotations

import hashlib

import httpx

from .paths import RAW

COMMIT = "96bcbb0bf31ff08ca3b73d1eec7da1cfe562dc3a"
BASE = f"https://media.githubusercontent.com/media/Mohamed-Yossri/Analyzing-_rEgypt/{COMMIT}/reddit_data"
FILES = {
    "Egypt_submissions.zst": ("ac87ca8e8a3761fe60a191080507de9c8703bb5c0ff30dba779ba24c0edde17f", 44_777_134),
    "Egypt_comments.zst": ("268561f2ebc94c8447a01a6b1d8f9dfadf21db59aa6d318564f47eb4f1ab8400", 192_217_008),
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(verify_existing: bool = True):
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (digest, size) in FILES.items():
        dest = RAW / name
        if dest.exists() and dest.stat().st_size == size and (not verify_existing or sha256(dest) == digest):
            print(f"{name}: present and verified")
            continue
        print(f"{name}: downloading {size / 1e6:.0f} MB ...")
        tmp = dest.with_suffix(".part")
        with httpx.stream("GET", f"{BASE}/{name}", follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
        if sha256(tmp) != digest:
            tmp.unlink()
            raise SystemExit(f"{name}: checksum mismatch, download discarded")
        tmp.replace(dest)
        print(f"{name}: downloaded and verified")


if __name__ == "__main__":
    main()

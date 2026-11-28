"""Central file locations. Everything under data/ is local and gitignored."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
CACHE = DATA / "cache"
LABELING = DATA / "labeling"          # files with raw post text for manual labeling (never commit)
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
LEXICONS = ROOT / "src" / "lexicons"

# Raw Pushshift-style subreddit dumps. The pipeline looks in data/raw/ first and falls back
# to the original reddit_data/ location (where they live in the first commit, via Git LFS).
def raw_dump(kind: str) -> Path:
    name = f"Egypt_{kind}.zst"
    for d in (RAW, ROOT / "reddit_data"):
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(
        f"{name} not found in data/raw/ or reddit_data/. Restore it with:\n"
        f"  git lfs fetch origin 96bcbb0 && git checkout 96bcbb0 -- reddit_data/{name}\n"
        f"  (then optionally move it to data/raw/ and `git rm --cached` it)"
    )

for _d in (PROCESSED, CACHE, LABELING, TABLES, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

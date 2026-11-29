"""Reproduce the whole study from the raw dumps with one command:

    python run_pipeline.py              # everything that can run with what is available
    python run_pipeline.py --from tag   # restart from a later stage

Stages (in order):
  data       download the raw dumps into data/raw/ if missing (~237 MB, SHA-256 verified)
  ingest     raw .zst dumps -> local parquet tables (+ data overview)
  tagger     build the corpus-derived part of the token language tagger
  tag        tag every post/comment; code-switching metrics per document
  lexicon    trilingual loneliness/distress lexicon hits (+ expansion candidates)
  sample     stratified LLM sample (wave 1: 1,500 posts + nested 200-post manual sheet; wave 2: +2,115)
  llm        LLM-assisted labels (needs NVIDIA_KEY or GROQ_TOKEN; cached, so re-runs are free)
  models     off-the-shelf EN / AR classifiers on the sample (local `transformers`, or scores from
             notebooks/colab_model_scores.ipynb placed in data/cache/)
  analysis   all tables in results/tables/
  figures    results/figures/*.png
  report     numbers into README.md (between markers) and results/HEADLINE.md
Stages that cannot run (missing key, missing labels, missing package) are skipped with a message;
their cached outputs in data/ are used when present.
"""
import argparse
import importlib
import os
import sys
import time

STAGES = ["data", "ingest", "tagger", "tag", "lexicon", "sample", "llm", "models", "analysis", "figures", "report"]


def run(stage: str):
    t = time.time()
    print(f"\n=== {stage} ===", flush=True)
    if stage == "data":
        importlib.import_module("src.get_data").main(verify_existing=False)
    elif stage == "ingest":
        importlib.import_module("src.ingest").main()
    elif stage == "tagger":
        importlib.import_module("src.build_tagger").main()
    elif stage == "tag":
        importlib.import_module("src.tag_corpus").main()
    elif stage == "lexicon":
        lx = importlib.import_module("src.lexicon")
        lx.match_all()
        lx.expand()
    elif stage == "sample":
        sm = importlib.import_module("src.sample")
        sm.main()      # wave 1 (never redrawn once it exists)
        sm.extend()    # wave 2 (added once)
    elif stage == "llm":
        ll = importlib.import_module("src.llm_label")
        ll.load_keys()
        provider = "nim" if os.environ.get("NVIDIA_KEY") else ("groq" if os.environ.get("GROQ_TOKEN") else None)
        if provider:
            cap = int(os.environ.get("LLM_MAX_REQUESTS", "260"))
            if provider == "nim":   # cached posts / sentences cost nothing on a re-run
                ll.run(provider, max_requests=cap, model=ll.PRIMARY_MODEL)     # all sample waves
                ll.run(provider, max_requests=cap, model=ll.SECOND_MODEL)      # agreement check (wave 1)
                ll.run_v2(max_requests=cap)                                    # strict prompt + personal flag (wave 1)
                importlib.import_module("src.sentences").label(cap)            # within-post script choice
            else:
                ll.run(provider, max_requests=cap)
        elif (importlib.import_module("src.paths").CACHE / "llm_labels.jsonl").exists():
            print("no API key; exporting cached LLM labels")
            ll.export()
            if ll.V2_CACHE.exists():
                ll.export_v2()
            importlib.import_module("src.sentences").export()
        else:
            print("SKIPPED: no NVIDIA_KEY / GROQ_TOKEN and no cached LLM labels")
    elif stage == "models":
        # uses cached scores, or data/cache/model_scores_by_text.csv.gz from notebooks/colab_model_scores.ipynb,
        # or runs the two models locally if `transformers` is installed
        importlib.import_module("src.model_gap").main(os.environ.get("DEVICE", "cpu"))
    elif stage == "analysis":
        importlib.import_module("src.analysis").main()
    elif stage == "figures":
        importlib.import_module("src.figures").main()
    elif stage == "report":
        importlib.import_module("src.report").main()
    print(f"--- {stage}: {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=STAGES, default=STAGES[0])
    ap.add_argument("--only", choices=STAGES, default=None)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    for s in ([a.only] if a.only else STAGES[STAGES.index(a.start):]):
        run(s)

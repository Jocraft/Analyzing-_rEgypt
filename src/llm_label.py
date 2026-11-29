"""Stage 5: LLM-assisted labelling of the stratified sample (labels are LLM-ASSISTED, not gold).

  python -m src.llm_label --provider nim  --max-requests 250
  python -m src.llm_label --provider groq --max-requests 250

Keys are read from the environment (NVIDIA_KEY, GROQ_TOKEN) or from a gitignored `.env` file at
the repo root. Nothing identifying is sent: posts are title+body only, `u/name` mentions are
already masked at ingestion, and texts are truncated to MAX_CHARS characters.
Every response is cached in data/cache/llm_labels.jsonl (local, gitignored) keyed by
(model, prompt version, text hash), so re-running never re-sends a post.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time

import httpx
import pandas as pd

from .paths import CACHE, PROCESSED, ROOT

PROMPT_VERSION = "v1"
PRIMARY_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"   # used for all silver-label analyses
SECOND_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"  # independent second labeller (agreement check)
MAX_CHARS = 1200
BATCH = 8
LABELS = ("loneliness", "other_distress", "neither")
THEMES = ("family", "romantic_relationship", "marriage_pressure", "friendship_social", "work_career",
          "money_economy", "study_university", "living_abroad_migration", "moving_new_city",
          "physical_health", "mental_health_treatment", "religion", "politics_country", "other")

PROVIDERS = {
    # Model choice (Nov 2026 NIM catalog) was made on 8 synthetic, hand-written posts (no real data):
    # nemotron-3-ultra (thinking off) and nemotron-3.5-lightning both labelled 8/8 with valid JSON.
    "nim": dict(url="https://integrate.api.nvidia.com/v1", key_env="NVIDIA_KEY", min_interval=1.6,
                models=["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3.5-lightning-30b-a3b",
                        "meta/llama-3.3-70b-instruct", "qwen/qwen2.5-72b-instruct"]),
    "groq": dict(url="https://api.groq.com/openai/v1", key_env="GROQ_TOKEN", min_interval=2.5,
                 models=["llama-3.3-70b-versatile", "meta-llama/llama-4-maverick-17b-128e-instruct",
                         "llama-3.1-70b-versatile"]),
}

SYSTEM = f"""You annotate Reddit posts from r/Egypt for an academic study of how people express loneliness
and emotional distress. Posts may be written in English, Egyptian Arabic (Arabic script), Franco-Arabic /
Arabizi (Egyptian Arabic in Latin letters with digits: 3=ع, 7=ح, 2=ء or ق, 5=خ, 8=غ or ق), or a mix.

For each post choose exactly one label:
- "loneliness": the AUTHOR expresses their OWN loneliness or social isolation: feeling alone or lonely,
  having no one to talk to, no friends, feeling disconnected, left out or invisible, or reaching out
  because they are lonely. If loneliness is present together with other distress, choose "loneliness".
- "other_distress": the AUTHOR expresses their OWN emotional distress, but loneliness is not central:
  sadness, depression, anxiety or panic, hopelessness, feeling overwhelmed, burned out, broken or
  suffocated (m5no2 / مخنوق), grief, crying, self-harm or suicidal thoughts.
- "neither": everything else, including general discussion of mental health or loneliness, posts about
  other people, news, jokes, memes, questions or recommendations (e.g. asking for a therapist) WITHOUT the
  author describing their own distress, and ordinary complaints (traffic, prices, bureaucracy) without
  emotional distress.

Also give:
- "themes": for loneliness / other_distress only, the life domains the distress is tied to, from
  {list(THEMES)} (zero or more; [] for "neither").
- "confidence": 1 (unsure), 2 (fairly sure) or 3 (sure).

Return ONLY a JSON array, one object per post, in order:
[{{"i": 1, "label": "...", "themes": [...], "confidence": 2}}, ...]"""


# Prompt v2 (robustness check, wave 1 only): a stricter boundary for "other_distress" (complaints about the
# country / economy / society are "neither" unless the author describes their own emotional state) and a
# "personal" flag, to test whether Arabic script tracks distress or simply personal posts.
SYSTEM_V2 = """You annotate Reddit posts from r/Egypt for an academic study. Posts may be in English, Egyptian
Arabic (Arabic script), Franco-Arabic / Arabizi (Latin letters with digits: 3=ع, 7=ح, 2=ء or ق, 5=خ), or a mix.

For each post give:
1. "label", exactly one of:
   - "loneliness": the AUTHOR explicitly describes their OWN loneliness or social isolation (feeling alone or
     lonely, no one to talk to, no friends, left out, disconnected). Takes precedence over other_distress.
   - "other_distress": the AUTHOR explicitly describes their OWN emotional state of distress: sadness,
     depression, anxiety or panic, hopelessness, despair, burnout, feeling broken or suffocated, grief,
     crying, self-harm or suicidal thoughts.
   - "neither": everything else. Be strict: frustration, anger or complaints about the country, the economy,
     prices, the government, bureaucracy, society or other people are "neither" UNLESS the author also
     describes their own emotional state as above. Posts about other people's problems, news, opinions,
     jokes and requests for information or recommendations are "neither".
2. "personal": true if the post is mainly about the author's own life or situation (a personal story,
   personal question or personal experience), false if it is general discussion, news, opinion about society,
   a meme/joke, or a request for information that is not about the author's own situation.

Return ONLY a JSON array, one object per post, in order: [{"i": 1, "label": "...", "personal": true}, ...]"""


def load_keys():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*([A-Z_]+)\s*=\s*['\"]?([^'\"\s]+)", line)
            if m and not os.environ.get(m.group(1)):
                os.environ[m.group(1)] = m.group(2)


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def truncate(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS].rsplit(" ", 1)[0] + " [...]"


class Cache:
    def __init__(self, path=CACHE / "llm_labels.jsonl"):
        self.path = path
        self.d = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.d[(r["model"], r["prompt_version"], r["key"])] = r

    def get(self, model, key):
        return self.d.get((model, PROMPT_VERSION, key))

    def put(self, rec):
        self.d[(rec["model"], rec["prompt_version"], rec["key"])] = rec
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class Client:
    def __init__(self, provider: str, model: str | None = None):
        cfg = PROVIDERS[provider]
        load_keys()
        self.key = os.environ.get(cfg["key_env"])
        if not self.key:
            raise SystemExit(f"{cfg['key_env']} is not set (environment or .env). LLM labelling skipped.")
        self.url, self.min_interval, self.last = cfg["url"], cfg["min_interval"], 0.0
        self.http = httpx.Client(timeout=120, headers={"Authorization": f"Bearer {self.key}"})
        self.model = model or self._pick(cfg["models"])

    def _pick(self, prefs):
        try:
            r = self.http.get(f"{self.url}/models")
            r.raise_for_status()
            have = {m["id"] for m in r.json().get("data", [])}
            for m in prefs:
                if m in have:
                    return m
        except Exception as e:  # listing not available: fall back to the first preference
            print("model listing failed:", e)
        return prefs[0]

    def chat(self, user: str, max_tokens: int, system: str | None = None, attempts: int = 10) -> str:
        """One completion with rate limiting and exponential backoff. Raises RuntimeError after `attempts`
        failures; callers skip that batch (it is retried on the next run because nothing is cached for it)."""
        last_status = None
        for attempt in range(attempts):
            wait = self.min_interval - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            try:
                extra = {"chat_template_kwargs": {"enable_thinking": False}} if "nemotron" in self.model else {}
                r = self.http.post(f"{self.url}/chat/completions", json=dict(
                    model=self.model, temperature=0, max_tokens=max_tokens,
                    messages=[{"role": "system", "content": system or SYSTEM}, {"role": "user", "content": user}], **extra))
                last_status = r.status_code
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(90, 2 ** attempt * 3))
                    continue
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"] or ""
            except (httpx.HTTPError, KeyError, ValueError) as e:
                print("request error:", type(e).__name__, str(e)[:120])
                time.sleep(min(90, 2 ** attempt * 3))
        raise RuntimeError(f"API failed {attempts} times (last HTTP status {last_status})")


def parse(content: str, n: int) -> list[dict] | None:
    m = re.search(r"\[.*\]", content, re.S)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = {}
    for o in arr:
        try:
            i = int(o.get("i"))
        except (TypeError, ValueError):
            continue
        lab = str(o.get("label", "")).strip().lower()
        if lab not in LABELS:
            continue
        themes = [t for t in (o.get("themes") or []) if t in THEMES]
        conf = o.get("confidence")
        out[i] = dict(label=lab, themes=themes if lab != "neither" else [], confidence=conf)
    return [out.get(i) for i in range(1, n + 1)]


def run(provider: str, max_requests: int, model: str | None = None, sample_file: str = "llm_sample.parquet"):
    samp = pd.read_parquet(PROCESSED / sample_file)
    cache = Cache()
    client = Client(provider, model)
    print("provider", provider, "model", client.model)
    todo = [(r.sample_id, truncate(r.text)) for r in samp.itertuples()]
    todo = [(sid, t, text_key(t)) for sid, t in todo]
    pending = [x for x in todo if cache.get(client.model, x[2]) is None]
    print(f"{len(todo)} posts, {len(pending)} not yet labelled by {client.model}")
    n_req = 0
    for b in range(0, len(pending), BATCH):
        if n_req >= max_requests:
            print("request cap reached")
            break
        batch = pending[b:b + BATCH]
        user = "\n\n".join(f"### Post {i}\n{t}" for i, (_, t, _) in enumerate(batch, 1))
        try:
            content = client.chat(user, max_tokens=70 * len(batch) + 50)
        except RuntimeError as e:
            print("batch skipped:", e)
            n_req += 1
            continue
        n_req += 1
        parsed = parse(content, len(batch))
        if parsed is None:  # retry one by one
            parsed = []
            for _, t, _ in batch:
                try:
                    c1 = client.chat(f"### Post 1\n{t}", max_tokens=120)
                except RuntimeError:
                    c1 = ""
                n_req += 1
                p1 = parse(c1, 1)
                parsed.append(p1[0] if p1 else None)
        for (sid, t, k), p in zip(batch, parsed):
            if p is not None:
                cache.put(dict(model=client.model, prompt_version=PROMPT_VERSION, key=k, **p))
        if n_req % 20 == 0:
            print(f"{n_req} requests, {min(b + BATCH, len(pending))}/{len(pending)} posts")
    export()


def export(model: str | None = None):
    """Join cached labels back to the sample (local file; contains no text)."""
    samp = pd.read_parquet(PROCESSED / "llm_sample.parquet")
    cache = Cache()
    models = sorted({k[0] for k in cache.d}) if model is None else [model]
    rows = []
    for r in samp.itertuples():
        k = text_key(truncate(r.text))
        for m in models:
            c = cache.get(m, k)
            if c:
                rows.append(dict(sample_id=r.sample_id, model=m, llm_label=c["label"],
                                 llm_themes="|".join(c["themes"]), llm_conf=c.get("confidence")))
    out = pd.DataFrame(rows)
    out.to_parquet(PROCESSED / "llm_labels.parquet", index=False)
    print(out.groupby("model")["llm_label"].value_counts())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=list(PROVIDERS), default="nim")
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-requests", type=int, default=250)
    ap.add_argument("--export-only", action="store_true")
    a = ap.parse_args()
    export() if a.export_only else run(a.provider, a.max_requests, a.model)


# ------------------------------------------------------------------------------------------------
# Prompt v2 (robustness): stricter distress boundary + "personal" flag, wave 1 only, separate cache.
# ------------------------------------------------------------------------------------------------
V2_CACHE = CACHE / "llm_labels_v2.jsonl"


def _parse_v2(content: str, n: int):
    m = re.search(r"\[.*\]", content, re.S)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = {}
    for o in arr:
        try:
            i = int(o.get("i"))
        except (TypeError, ValueError):
            continue
        lab = str(o.get("label", "")).strip().lower()
        pers = o.get("personal")
        if lab in LABELS and isinstance(pers, bool):
            out[i] = dict(label=lab, personal=pers)
    return [out.get(i) for i in range(1, n + 1)]


def run_v2(max_requests: int = 260, model: str = PRIMARY_MODEL):
    samp = pd.read_parquet(PROCESSED / "llm_sample.parquet")
    if "wave" in samp.columns:
        samp = samp[samp["wave"] == 1]
    cache = Cache(V2_CACHE)
    client = Client("nim", model)
    todo = [(r.sample_id, truncate(r.text)) for r in samp.itertuples()]
    pending = [(sid, t, text_key(t)) for sid, t in todo if cache.d.get((client.model, "v2", text_key(t))) is None]
    print(f"v2: {len(todo)} posts, {len(pending)} pending ({client.model})")
    n_req = 0
    for b in range(0, len(pending), BATCH):
        if n_req >= max_requests:
            break
        batch = pending[b:b + BATCH]
        user = "\n\n".join(f"### Post {i}\n{t}" for i, (_, t, _) in enumerate(batch, 1))
        try:
            parsed = _parse_v2(client.chat(user, max_tokens=40 * len(batch) + 50, system=SYSTEM_V2), len(batch))
        except RuntimeError as e:
            print("v2 batch skipped:", e)
            parsed = None
        n_req += 1
        if parsed is None:
            parsed = [None] * len(batch)
        for (sid, t, k), p in zip(batch, parsed):
            if p is not None:
                cache.put(dict(model=client.model, prompt_version="v2", key=k, **p))
        if n_req % 20 == 0:
            print(f"v2: {n_req} requests")
    export_v2()


def export_v2():
    samp = pd.read_parquet(PROCESSED / "llm_sample.parquet")
    cache = Cache(V2_CACHE)
    rows = []
    for r in samp.itertuples():
        k = text_key(truncate(r.text))
        for (m, pv, key), c in cache.d.items():
            if key == k and pv == "v2":
                rows.append(dict(sample_id=r.sample_id, model=m, v2_label=c["label"], v2_personal=c["personal"]))
    out = pd.DataFrame(rows).drop_duplicates(["sample_id", "model"])
    out.to_parquet(PROCESSED / "llm_labels_v2.parquet", index=False)
    print("v2 exported:", len(out), out["v2_label"].value_counts().to_dict() if len(out) else {})

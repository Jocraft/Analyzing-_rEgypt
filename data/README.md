# data/ (local only)

Everything in this folder except this file is gitignored, because it contains raw post text or derived per-post data.

| Path | Contents |
|---|---|
| `raw/` | `Egypt_submissions.zst`, `Egypt_comments.zst` (restore from commit `96bcbb0` via Git LFS, see the main README) |
| `processed/` | parquet tables written by the pipeline (cleaned text, per-post tags and metrics, the 1,500-post sample, labels) |
| `cache/` | author-hash salt, username hashes (privacy filter), LLM label cache, model scores |
| `labeling/` | the 200-post manual-labelling sheet and offline tool, tagger-validation sheets |

Never commit anything from here, and never share the labelling files: they contain unmodified posts about mental health.

"""Stage 2b: tag every submission and comment with the token tagger; store per-document metrics.

Outputs (local): data/processed/submissions_tagged.parquet, data/processed/comments_tagged.parquet
Outputs (committed): results/tables/language_overview.csv (aggregate token/post shares)
"""
import pandas as pd

from .langtag import Tagger, cs_metrics
from .paths import PROCESSED, TABLES

MIN_LANG_TOKENS = 5   # analysis corpus: >= 5 language-tagged tokens


def tag_frame(texts: pd.Series, tagger: Tagger) -> pd.DataFrame:
    rows = []
    for t in texts:
        _, labels = tagger.tag(t)
        rows.append(cs_metrics(labels))
    return pd.DataFrame(rows, index=texts.index)


def main():
    tagger = Tagger()
    sub = pd.read_parquet(PROCESSED / "submissions.parquet")
    sub["text"] = (sub["title"] + "\n" + sub["body"]).str.strip()
    sub = sub.join(tag_frame(sub["text"], tagger))
    sub["has_body"] = sub["body_status"] == "available"
    # Main analysis corpus: text posts with an available body, not exact duplicates, not bots.
    sub["in_corpus"] = sub["has_body"] & ~sub["dup_text"] & ~sub["is_bot"] & (sub["n_lang"] >= MIN_LANG_TOKENS)
    sub["year"] = sub["created"].dt.year
    sub.to_parquet(PROCESSED / "submissions_tagged.parquet", index=False)

    com = pd.read_parquet(PROCESSED / "comments.parquet")
    com = com[(com["body_status"] == "available") & ~com["is_bot"]].copy()
    com = com.join(tag_frame(com["body"], tagger))
    com["in_corpus"] = com["n_lang"] >= MIN_LANG_TOKENS
    com["year"] = pd.to_datetime(com["created_utc"], unit="s", utc=True).dt.year
    com.drop(columns=["body"]).to_parquet(PROCESSED / "comments_tagged.parquet", index=False)

    rows = []
    for name, df in [("submissions (analysis corpus)", sub[sub["in_corpus"]]),
                     ("submissions (all with any text)", sub[sub["n_lang"] > 0]),
                     ("comments (>= 5 language tokens)", com[com["in_corpus"]])]:
        tok = df[["n_en", "n_ar", "n_az"]].sum()
        rows.append(dict(
            corpus=name, n_docs=len(df),
            token_share_en=tok["n_en"] / tok.sum(), token_share_ar=tok["n_ar"] / tok.sum(),
            token_share_az=tok["n_az"] / tok.sum(),
            share_docs_mixed_any=df["mixed_any"].mean(), share_docs_mixed_2tok=df["mixed_2tok"].mean(),
            share_docs_with_az=df["has_az"].mean(), share_docs_with_ar=df["has_ar"].mean(),
            mean_switch_per100=df["switch_per100"].mean(),
            share_group_english=(df["lang_group"] == "English").mean(),
            share_group_arabic=(df["lang_group"] == "Arabic").mean(),
            share_group_mixed=(df["lang_group"] == "Mixed/Arabizi").mean(),
        ))
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "language_overview.csv", index=False, float_format="%.4f")
    print(out.T)


if __name__ == "__main__":
    main()

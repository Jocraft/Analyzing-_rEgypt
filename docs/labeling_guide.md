# Labelling guide

The same three-way schema is used for the author's manual (gold) labels and for the LLM-assisted
(silver) labels. Labels describe what a **post** expresses, never a diagnosis of a person.

| Label | Use it when |
|---|---|
| `loneliness` | The author expresses their **own** loneliness or social isolation: feeling alone or lonely, having no one to talk to, no friends, feeling disconnected, left out or invisible, or reaching out *because* they are lonely. If loneliness appears together with other distress, choose `loneliness`. |
| `other_distress` | The author expresses their **own** emotional distress, but loneliness is not central: sadness, depression, anxiety or panic, hopelessness, being overwhelmed or burned out, feeling broken or suffocated (*m5no2* / مخنوق), grief, crying, self-harm or suicidal thoughts. |
| `neither` | Everything else: general discussion of mental health or loneliness, posts about other people, news, jokes, memes, questions or recommendations (e.g. asking for a therapist) **without** the author describing their own distress, and ordinary complaints (traffic, prices, bureaucracy) without emotional distress. |

Notes
- Judge the text as written; do not infer distress from the topic alone (a post asking where to find a
  psychiatrist is `neither` unless the author describes their own state).
- Language does not matter: English, Arabic script, Franco-Arabic (Arabizi) or a mix are labelled the same way.
- Mark `unsure` when the post is ambiguous (sarcasm, very short, truncated). Unsure items stay in the
  agreement statistics; the count of unsure items is reported.

## How to label (about 60-75 minutes for 200 posts)

Short on time? Label as many as you can, in the order shown (the order is random). Around 100 posts already gives
a usable agreement check; the analysis re-weights by the posts actually labelled in each stratum and every table
reports the real count (`n_gold` of 200 planned).

1. Open `data/labeling/label_tool.html` in a browser (it works offline; nothing is uploaded).
2. Read each post and press `1` (loneliness), `2` (other distress) or `3` (neither); `U` toggles
   *unsure*; arrow keys move between posts. Progress is saved in the browser as you go.
3. Press **Export CSV** and save `manual_labels_200_filled.csv` into `data/labeling/`.
4. Run `python run_pipeline.py --from models`: it recomputes the model-gap test on your labels, all analyses, the
   figures, the README numbers and `results/HEADLINE.md` (about 6 minutes, no API calls).

Alternatively, fill the `label` column of `data/labeling/manual_labels_200.csv` directly with
`L`, `D` or `N` (and `x` in `unsure`). Both files are local and gitignored: they contain post text.

# Loneliness, distress and code-switching on r/Egypt

[![tests](https://github.com/Mohamed-Yossri/Analyzing-_rEgypt/actions/workflows/tests.yml/badge.svg)](https://github.com/Mohamed-Yossri/Analyzing-_rEgypt/actions/workflows/tests.yml)

*A small, reproducible study of how Egyptians on Reddit write about loneliness and emotional distress in
English, Arabic script and Franco-Arabic (Arabizi).*

> **Content note.** This project studies posts about loneliness, depression, self-harm and suicidal thoughts.
> No post is quoted here. The examples below are paraphrased composites written for illustration; none of them is
> a real post. If you are struggling, please reach out to someone you trust or to a local mental-health hotline or
> emergency service.

## Summary

<!-- SUMMARY:START -->
Using 142,253 r/Egypt submissions (2008-2023), of which 30,663 are text posts with enough text to analyse, I built a transparent token-level tagger for English, Arabic script and Franco-Arabic (Arabizi), a trilingual loneliness/distress lexicon, and LLM-assisted labels for a stratified sample of 3,615 posts. Weighted to the corpus, about 2.4% of text posts express loneliness and 7.7% other emotional distress (LLM-assisted). Posts that an LLM labelled as expressing the author's own distress contained Arabic script far more often than other posts (64% vs 31%; adjusted odds ratio 2.05 [1.43, 2.99]), a gap that came from depression-, anxiety- and hopelessness-type distress rather than loneliness, while mixing languages as such and Franco-Arabic (Arabizi) made no clear difference. Against 200 posts I labelled by hand, the LLM agreed at Cohen's kappa = 0.63 [0.53, 0.72] overall (0.55 on mixed-language, 0.61 on Arabic, 0.69 on English posts) and missed more distress than it invented; recalibrated with the hand labels, posts containing Arabic script remain more likely to express distress (+14 points, 95% CI -3 to +30), so the Arabic-script result is suggestive but not conclusive. Two small off-the-shelf classifiers, routed by script, were also least accurate on mixed posts against the hand labels (AUC 0.68 vs 0.73 English and 0.73 Arabic), so both the LLM labeller and the monolingual classifiers do worst where Egyptians mix languages, although the differences are small and within the uncertainty of 200 labels. Arabizi is rare everywhere (~0.25% of tokens).
<!-- SUMMARY:END -->

## Research question

1. How do Egyptians on r/Egypt express loneliness and emotional distress?
2. Do loneliness/distress posts code-switch (English / Arabic script / Arabizi) more or less than other posts?
3. Do off-the-shelf English-only or Arabic-only classifiers miss distress more often when the text is mixed?

What the data suggests changing: on this English-majority forum the informative variable is not switching
frequency but **which script a post is written in**. With LLM labels, the script signal belongs to distress such as
depression, anxiety or hopelessness rather than to loneliness; 200 manual labels point the same way without settling
it, and they show the labelling tools are somewhat less reliable on mixed-language posts. So the question that this pilot
actually supports is a measurement question: *"Can we measure distress reliably when Egyptians mix English, Arabic
script and Arabizi, and does language choice carry distress once we can?"* Two things limit what this corpus can
answer: Arabizi is rare (well under 1% of tokens), and the subreddit itself shifted from English toward Arabic script
over 2019-2023, so time has to be controlled in every comparison.

## Data and method

**Data.** The Pushshift-style r/Egypt dumps (all submissions and comments, Aug 2008 to Dec 2023) read directly from
the zstandard-compressed files (`src/ingest.py`), not from the old cleaned CSV, which has mis-parsed rows. Text is
cleaned (HTML entities, URLs, markdown links, zero-width characters) and `u/name` mentions are masked. Authors are
replaced by a salted hash that never leaves the machine; it is used only to cap how many posts one person contributes
to a sample and to cluster the bootstrap. The analysis unit is the **submission with body text** (title + body).

**Token-level language tagging** (`src/langtag.py`). Every word token is tagged Arabic script, English, Arabizi, or
*other* (names, numbers). Arabic script is detected deterministically. A Latin-script token is Arabizi if it uses
Arabizi digits as letters (3ayez, ma3lesh, 7aga; with exclusions such as 3rd, 5k, ps4, cat6), is in a curated
Arabizi list (~330 forms), or is a frequent word whose occurrences sit near confident Arabizi in at least 40% of
cases (a corpus-derived "affinity"; words below 3% are English). Ambiguous forms (*ana, el, ya, mesh, bas*) and rare
words take the majority label of their neighbours. Code-switching metrics per post: mixes at least two languages
(at least 1 token each; robustness: at least 2 each), contains Arabic script, contains Arabizi, switch points per 100
language tokens. The tagger was validated on a blind, stratified, population-weighted sample of 350 held-out tokens
and 160 posts (Section 1).

**Finding loneliness and distress.** (i) A trilingual lexicon (`src/lexicons/distress_lexicon.tsv`): seed
expressions in English, Arabic script and Arabizi (*lonely / وحيد / wa7eed*, *no one to talk to / مفيش حد /
mafeesh 7ad*, *depressed / مكتئب / mekta2eb*, *مخنوق / m5no2*), in a *core* (first-person) and a *broad* (topic) tier,
expanded with terms over-represented in core-matched posts (log-odds with an informative Dirichlet prior) and kept
only after manual review. (ii) **LLM-assisted labelling** (`src/llm_label.py`) of a stratified sample (lexicon status
x language group, at most 2 posts per author, inverse-probability weights) into *loneliness*, *other emotional
distress* or *neither* (schema: `docs/labeling_guide.md`), plus theme tags. Wave 1 drew 1,500 posts; wave 2 added
2,115 more (a census of the lexicon-hit strata and more posts without lexicon hits), which cut the largest sampling
weight from 172 to 24. (iii) **Manual labels**: a 200-post subset of wave 1, drawn by the same strata without looking
at LLM output, for the author to label (gold set).

**Analysis** (`src/analysis.py`, `src/stats.py`). Weighted estimates with stratified-bootstrap 95% CIs on the
sample; author-cluster bootstrap on the full corpus; logistic regressions with length and year fixed effects.
Robustness: a second, independent LLM; posts on which both LLMs agree; a stricter second prompt that also flags
whether a post is about the author's own life (to separate *distress* from *personal posts in general*).
**Within-post script choice** (`src/sentences.py`): in distress posts that mix scripts, each sentence is tagged Arabic
or Latin script and judged (LLM-assisted, script-blind instruction) for whether it expresses the author's own
feelings; sentences are compared within the same post. **Community response**: replies from other users (counts,
unanswered posts, language of replies). **Model-gap test** (`src/model_gap.py`): a small English emotion model and a
small dialectal-Arabic sentiment model, alone and combined, scored per language group (run on a Colab GPU,
`notebooks/colab_model_scores.ipynb`).

## Results

Every number in this section and in [`results/HEADLINE.md`](results/HEADLINE.md) is written by `src/report.py` from
the tables in [`results/tables/`](results/tables/); file names are given in brackets.

<!-- RESULTS:START -->
### 1. Data and languages
- **Submissions:** 142,253 (2008-08-12 to 2023-12-31), no duplicate IDs. Body text is available for 31,043; 34,016 bodies are `[removed]`, 14,099 `[deleted]` and 63,095 are link/image posts. 246 exact-duplicate text posts were dropped. **Analysis corpus: 30,663 text posts** with at least 5 language-tagged tokens.
- **Comments:** 1,248,706 (100 duplicate IDs removed); 885,369 non-bot comments with at least 5 language tokens (used only descriptively).
- **Language mix (tokens, analysis corpus):** English 69.6%, Arabic script 30.2%, Arabizi 0.25%. 20.5% of posts mix at least two of the three (14.8% with at least 2 tokens of each); 6.7% contain any Arabizi token.
- **Tagger validation** (`tagger_validation_test.json`, `tagger_validation_posts.json`; labelled by Claude, blind to the tagger output, not yet checked by the author): on 350 held-out Latin-script tokens, English and Arabizi were almost never confused with each other; most errors were proper names. Token-level Arabizi precision 0.84 [0.78, 0.91]. At the post level, "contains Arabizi" has precision 0.72 [0.60, 0.83] and recall 0.64 [0.46, 0.89] (60 + 100 posts checked), so **Arabizi results are noisy**; Arabic-script detection is deterministic.

### 2. Labels: lexicon, LLM and manual
- **Lexicon** (`lexicon_summary.json`, corrected v2): 350 of 30,663 posts hit the core loneliness patterns and 728 the core distress patterns (2,082 and 7,355 comments). Against the LLM labels, the lexicon version used to draw the sample had low precision and recall (`B_lexicon_vs_llm.csv`), so it serves for sampling, not measurement:

| Lexicon detector (v1, used for sampling) | Precision | Recall |
|---|---|---|
| loneliness core lexicon vs LLM loneliness | 0.33 | 0.28 |
| any core lexicon vs LLM distress (either) | 0.54 | 0.22 |
| core+broad lexicon vs LLM distress (either) | 0.44 | 0.40 |

  The English core loneliness patterns were mostly right (58% of sampled hits labelled loneliness) but the Arabic-script ones were not (20%): the pattern for وحيد (lonely) also matched الوحيد ("the only"). It was fixed afterwards (v2, used for the corpus-level tables) but the sample keeps the strata it was drawn with; the sampling weights keep the estimates unbiased, the bug only costs precision.
- **Sample** (`sample_design.csv`): wave 1 = 1,500 posts; wave 2 added 2,115 (every post in the lexicon-hit strata except the largest two, and more posts without lexicon hits), 3,615 in total; the largest sampling weight fell from 172 to 24.
- **LLM-assisted labels** (`B_meta.json`): 3,615 posts labelled by `nvidia/nemotron-3-ultra-550b-a55b` (temperature 0, batches of 8). A second, smaller LLM (`nvidia/nemotron-3.5-lightning-30b-a3b`) labelled the wave-1 posts: agreement kappa = 0.60 [0.56, 0.63] (3 classes), lowest on Arabic-script posts (kappa = 0.53) and highest on English (0.63). The second model labels more posts as distress. A spot check of Arabic-script posts that matched no lexicon pattern but were labelled distress found clear cases (hopelessness, exam failure, abuse) but also general complaints about the country, which the schema says should be "neither".
- **Weighted prevalence** (`B_label_prevalence_by_language.csv`): loneliness 2.4% [1.9%, 3.0%], other distress 7.7% [6.7%, 8.7%] of text posts. Other distress is labelled far more often in Arabic-script posts (20%) than in English posts (4%); the spot check raised the possibility that part of this gap is LLM behaviour; the stricter-prompt check in Section 3 gives no sign of that; nor do the manual labels: against them, the LLM's false-alarm rate is 9% on posts with Arabic script vs 6% without, while it misses distress more often on posts with Arabic script (33% vs 19%).
- **Manual (gold) labels** (`C_gold_agreement.json`): 200 of 200 planned posts labelled by the author (11 marked unsure). LLM vs author: Cohen's kappa = 0.63 [0.53, 0.72] (3 classes), 0.64 [0.53, 0.74] (distress vs neither); raw agreement 78%. By language group: Arabic 0.61 [0.43, 0.77] (n=67); English 0.69 [0.54, 0.84] (n=68); Mixed/Arabizi 0.55 [0.34, 0.73] (n=65).

  ![Validation](results/figures/fig6_validation.png)

  How the LLM errs against the manual labels (`C_llm_error_rates.csv`): it **misses** distress the author saw more often than it **invents** it, and both errors are most common on mixed posts.

  | Posts | LLM missed distress | LLM false alarm |
  |---|---|---|
  | English | 8/36 (22%) | 2/32 (6%) |
  | Arabic script | 10/36 (28%) | 2/31 (6%) |
  | Mixed / Arabizi | 10/27 (37%) | 4/38 (11%) |
  | No Arabic script | 7/36 (19%) | 2/33 (6%) |
  | Contains Arabic script | 21/63 (33%) | 6/68 (9%) |

### 3. Do loneliness / distress posts code-switch more?
![Code-switching in distress vs other posts](results/figures/fig1_codeswitching_distress_vs_other.png)

| Metric (`B_cs_by_llm_label.csv`) | Distress posts | Other posts | Difference [95% CI] | Same, second LLM |
|---|---|---|---|---|
| Mixes >= 2 languages | 29% | 19% | +10 points [+5, +16] | +13 points [+3, +24] |
| Mixes >= 2 languages (>= 2 tokens each) | 22% | 14% | +8 points [+4, +13] | +12 points [+3, +22] |
| Contains Arabic script | 64% | 31% | +33 points [+26, +39] | +42 points [+29, +54] |
| Contains Arabizi (noisy) | 9% | 7% | +3 points [-1, +7] | +2 points [-4, +10] |
| Switch points per 100 tokens | 0.84 | 1.25 | -0.41 [-0.64, -0.16] | +0.17 [-0.30, +0.71] |

All text posts, primary LLM labels, weighted to the corpus (n = 1125 distress and 2490 other labelled posts). Adjusting for post length and period (logistic regression, `B_cs_adjusted_odds_ratios.csv`), distress posts have odds ratio 1.29 [0.97, 1.81] of mixing languages and 2.05 [1.43, 2.99] of containing Arabic script. Restricted to posts that use distress vocabulary (a topic-matched comparison with smaller weights), the mixing gap is +7 points [+3, +11] while the Arabic-script gap is +17 points [+13, +22]. Loneliness posts on their own (n = 368): mixing +11 points [+1, +21], Arabic script +12 points [+2, +23] relative to other posts.


**By type of distress** (`B_cs_by_llm_label.csv`, `B_cs_adjusted_odds_ratios.csv`; adjusted = length and year fixed effects):

| | Contains Arabic script | Adjusted odds ratio | Mixes >= 2 languages | Adjusted odds ratio |
|---|---|---|---|---|
| Loneliness (n=368) | 43% vs 31% | 0.79 [0.45, 1.57] | 30% vs 19% | 1.37 [0.85, 2.26] |
| Other distress (n=757) | 70% vs 31% | 2.87 [2.01, 4.18] | 29% vs 19% | 1.27 [0.93, 1.80] |
| Either (n=1125) | 64% vs 31% | 2.05 [1.43, 2.99] | 29% vs 19% | 1.29 [0.97, 1.81] |

**Reading:** according to the LLM labels, on an English-majority subreddit, people describing their own distress more often write at least part of it in Arabic script; the raw gap holds under both LLM labellers and in the topic-matched comparison. Most of the extra "mixing" is exactly that: Arabic sentences or phrases inside otherwise English posts, and Arabic-script posts (of the distress posts that mix languages, 77% include Arabic script vs 69% of other mixing posts; Arabizi: 32% vs 35%, `B_mixed_composition.csv`), while Franco-Arabic shows no clear difference. Mixing as such does not differ once post length and year are held fixed, so the stronger signal is the **choice of Arabic script**, not switching frequency. The Arabic-script signal belongs to depression/anxiety/hopelessness-type distress; loneliness posts are linguistically like other posts after adjustment, which suggests that on this forum loneliness is written about in the forum's default language rather than "switched into". **On the manual labels alone** (no LLM involved; `C_cs_by_gold_label.csv`), other-distress posts contain Arabic script 50% of the time vs 30% for neither (+20 points [-11, +62]) and loneliness posts -5 points [-21, +20]: the same pattern as the LLM labels, but with intervals too wide to settle it. Recalibrating the LLM labels with the manual ones gives +14 points [-3, +30] (see the last robustness check).

*Manual labels alone* (`C_cs_by_gold_label.csv`, n = 200, weighted; difference from posts labelled neither): other distress, contains Arabic script: +20 points [-11, +62]; loneliness, contains Arabic script: -5 points [-21, +20]; other distress, mixes >= 2 languages: +7 points [-9, +32]; loneliness, mixes >= 2 languages: -2 points [-11, +15].

**Robustness checks** (the last one uses the manual labels):
- *Length and year fixed effects* (`B_cs_adjusted_odds_ratios.csv`): odds ratio 1.29 [0.97, 1.81] for mixing, 2.05 [1.43, 2.99] for Arabic script.
- *Only posts on which both LLMs agree* (`B_robust_consensus.csv`, 1,227 of 1,500 wave-1 posts): mixing +23 points [+8, +38], Arabic script +48 points [+34, +58].
- *Stricter labels* (`B_robust_v2.csv`; a second prompt that counts complaints about the country or economy as "neither" unless the author describes their own emotional state; agreement with the first prompt kappa = 0.79): mixing +10 points [+2, +19], Arabic script +37 points [+28, +45].
- *Personal posts only*: the same prompt flags whether a post is about the author's own life (66% of posts are). Among personal posts, distress posts vs other personal posts: mixing +8 points [-2, +17], Arabic script +32 points [+22, +40]. Among non-distress posts, personal vs impersonal: Arabic script +10 points [-1, +20]. Personal posts without distress are not clearly more Arabic than impersonal ones, so the Arabic-script signal is about distress, not about writing about one's own life. The stricter prompt moved a similar share of first-prompt distress posts to "neither" in every language group (Arabic 22%, English 19%, Mixed/Arabizi 22%), so it gives no sign that the first prompt was especially liberal with Arabic-script posts. 
- *Recalibrated with the manual labels* (`C_corrected_arabic.json`; two-phase estimator: within each combination of LLM label and script, the manual labels give the probability that a post is truly distress). The LLM labels distress in 18.9% of posts that contain Arabic script and 5.6% of posts that do not; recalibrated, the shares are 30% [21.2%, 42.3%] and 16% [5.0%, 31.7%], a difference of +14 points [-3, +30] (positive in 95% of bootstrap draws). Both shares are higher than the LLM's because the LLM misses distress the author saw. The direction holds, but the interval still includes no difference: suggestive, not conclusive. 

**Within a post: which sentences are written in Arabic script?**

![Sentence-level script choice](results/figures/fig5_sentence_script_choice.png)

(`E_sentence_script_choice.json`; 112 distress posts that contain both Arabic-script and Latin-script sentences, 1,036 sentences, 300 of them judged by the LLM to express the author's own feelings.) Pooled, 70% of feeling sentences vs 61% of other sentences are in Arabic script (+9 points [+1, +16]). Comparing sentences within the same post (94 posts with both kinds of sentence), the share in Arabic script is +11 points [+2, +20] higher for feeling sentences; it is higher in 64% of posts and lower in 36%. **But this difference disappears once sentence length is held fixed** (post fixed effects + log length: +0 points [-6, +5]): feeling sentences are longer (28 vs 20 words on average) and Arabic-script segments are longer too, plausibly because Arabic posts use fewer sentence-ending marks, so a longer segment is both more likely to be Arabic and more likely to contain a feeling. So there is **no within-post evidence** that people move feelings into Arabic script; the post-level association above stands on its own. The feeling judgement is LLM-assisted; it was instructed to ignore the script.

### 4. What loneliness posts are about
![Themes](results/figures/fig4_loneliness_themes.png)

LLM-assisted theme tags (`B_themes.csv`; unvalidated, several per post, weighted share with the number of tagged posts): friendship / social life 94% (n=339), romantic relationship 30% (n=81), living abroad / migration 21% (n=78), family 18% (n=82), mental-health treatment 16% (n=90), study / university 15% (n=81), work / career 10% (n=51), out of 368 loneliness posts. Friendship / social life dominates almost by definition; the next most frequent contexts are romantic relationship and living abroad / migration, with wide intervals. Marriage pressure, often assumed to be central, was tagged in 8% of loneliness posts.

### 5. How the community responds
Replies by other users (`D_community_response.csv`; the poster's own replies, bots and removed comments excluded; weighted). Distress posts received on average 21.0 replies vs 12.2 for other posts (+8.8 [+5.6, +12.1]), and 4.6% vs 10.1% received none (-5 points [-8, -2]): on this subreddit distress posts are answered more, not ignored. Replies to distress posts contain Arabic script more often (54% vs 27%). Much of this is repliers matching the post's language, but among posts that contain Arabic script, replies to distress posts are still more often in Arabic script (78% vs 70%, +9 points [+4, +13]); among posts without Arabic script there is no clear difference (+2 points [-1, +5]). Reply counts are as archived and include supportive and unsupportive replies alike.

### 6. Change over time
![Change over time](results/figures/fig3_time.png)

**r/Egypt itself moved toward Arabic** (`A_yearly_language.csv`, all text posts): the share containing Arabic script went from 5% in 2017 to 13% in 2020 and 63% in 2023, while the share containing any Arabizi went from 10% to 4%: the two scripts moved in opposite directions. Because distress posts also became more common (below), every comparison of distress and script in Section 3 adjusts for year.

(The lexicon-only yearly shares are in `A_yearly_shares.csv`; they are not used for conclusions because the number of posts with recoverable text jumps between years, e.g. 4,511 in 2022 vs 11,038 in 2023, and the lexicon's precision was not validated per year.)

With the LLM-assisted labels instead of the lexicon (`B_prevalence_by_period.csv`, weighted share of text posts): Loneliness: 2008-2019 1.4% [0.6%, 2.3%], 2020-2021 0.9% [0.6%, 1.1%], 2022-2023 3.8% [2.9%, 4.8%]; Other distress: 2008-2019 2.5% [1.3%, 3.9%], 2020-2021 3.2% [1.8%, 4.8%], 2022-2023 12.5% [10.7%, 14.1%]. Both shares are similar before and during 2020-2021 and higher in 2022-2023. Two checks (`B_period_checks.csv`): the rise is not the archive catching posts before moderators removed them (in 2022-2023, captured-then-removed posts were labelled distress 11% of the time vs 17% for kept posts), and it also appears in English-only posts (4% in 2008-2019 vs 11% in 2022-2023), so it is not only the shift to Arabic. It coincides with Egypt's 2022-2023 economic crisis, but this design cannot separate that from changes in who posts on the subreddit.

### 7. Do off-the-shelf classifiers miss distress in mixed text?
![Model gap](results/figures/fig2_model_gap.png)

Reference: gold (manual), unweighted labels (`model_gap_metrics.csv`, `model_gap_tests.csv`).

| System | Recall: English | Recall: Arabic | Recall: Mixed/Arabizi | AUC: English | AUC: Arabic | AUC: Mixed/Arabizi |
|---|---|---|---|---|---|---|
| English emotion model | 0.42 [0.26, 0.58] | 0.31 [0.16, 0.45] | 0.63 [0.45, 0.81] | 0.73 [0.62, 0.83] | 0.63 [0.49, 0.76] | 0.65 [0.51, 0.79] |
| Arabic sentiment model | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.63 [0.44, 0.81] | 0.50 [0.37, 0.64] | 0.73 [0.58, 0.84] | 0.71 [0.59, 0.83] |
| Routed by script | 0.42 [0.26, 0.58] | 1.00 [1.00, 1.00] | 0.67 [0.48, 0.84] | 0.73 [0.62, 0.83] | 0.73 [0.58, 0.84] | 0.68 [0.55, 0.81] |
| Either model | 0.42 [0.26, 0.58] | 1.00 [1.00, 1.00] | 0.89 [0.76, 1.00] | 0.72 [0.61, 0.83] | 0.73 [0.58, 0.84] | 0.73 [0.61, 0.86] |

Distress posts per group: English 36, Arabic 36, Mixed/Arabizi 27. Routed system, recall on Mixed/Arabizi minus monolingual: vs English +25 points [+3, +48]; vs Arabic -33 points [-52, -16]. **The hypothesis (lower recall on mixed text) is not consistently supported: recall on mixed posts is lower than on Arabic posts but higher than on English posts.** Recall depends on each model's threshold (the Arabic sentiment model also flags 77% of non-distress Arabic-script posts as negative), so the fairer comparison is the threshold-free AUC of the routed system: English 0.73, Arabic 0.73, Mixed/Arabizi 0.68. The weakest group is **Mixed/Arabizi** (its interval overlaps the others: English [0.62, 0.83], Arabic [0.58, 0.84], Mixed/Arabizi [0.55, 0.81]).
<!-- RESULTS:END -->

### Illustration (paraphrased composites, not real posts)

- A student who moved to Cairo for university writes, in English, about weekends with no one to talk to and asks
  whether anyone wants to meet up (loneliness, in the forum's default language).
- A young professional writes an Arabic-script post about feeling *مخنوق* (suffocated) by work and family
  expectations, with English only for job titles.
- A short Arabizi post asks whether anyone else feels *wa7eed* since their friends emigrated.

## Limitations

- **Labels.** The main comparison uses LLM-assisted labels. Two LLMs agree only moderately (kappa about 0.6). Against
  200 posts labelled by the author (one annotator; no second human, so human-human agreement is unknown), the LLM
  agrees at kappa about 0.63, a little lower on mixed posts, and misses distress more often than it invents it.
  Recalibrated with the manual labels, the Arabic-script result keeps its direction but its interval includes no
  difference: treat it as a hypothesis for a larger, doubly-annotated sample. Theme tags are LLM-assisted and
  unvalidated.
- **Weights and precision.** Loneliness posts are rare (a few percent of posts). The stratified design makes them
  numerous in the sample, but posts from the large strata without lexicon hits carry big weights; wave 2 cut the
  largest weight from 172 to 24, yet loneliness-only intervals remain wider than the pooled distress ones.
- **Sentence-level judgements** (which sentences express the author's feelings) are LLM-assisted and unvalidated;
  the instruction asks the model to ignore script, but a model that reads emotion more easily in one script would
  bias the within-post comparison. Sentence splitting relies on punctuation and line breaks.
- **Community response** counts replies as archived; it says nothing about whether replies were supportive.
- **Arabizi measurement is noisy** (post-level precision about 0.7, recall about 0.6), mostly because of proper names
  written in Arabizi and Arabic loanwords inside English sentences. Validation labels were produced by Claude (an AI
  assistant) blind to the tagger output, not yet by the author. The token-level test was scored before a final small
  fix (digit tokens whose letters are English words, e.g. *cat6*); the post-level check used the final tagger.
- **Lexicon bug.** The first lexicon matched الوحيد ("the only") as "lonely"; it was fixed after the sample was drawn.
  The sample keeps its original strata; weights keep estimates unbiased, the bug only reduced efficiency.
- **Selection.** 48k submissions lost their text to removal or deletion; people may delete distress posts more
  often. How the archive captured text changes over time (e.g. 2023), so yearly shares are descriptive only.
- **Population.** r/Egypt is English-dominant and skews young, urban, educated and diaspora. Nothing here describes
  Egyptians in general. Comments were tagged and used for reply counts and reply language, but not labelled.
- **No individual inference.** Labels describe what a post expresses, not a person's mental state. This is not a
  diagnostic tool and should not be used as one.

## Ethics

The data are public Reddit posts from a widely shared research dump, but they touch mental health, so: no
usernames, author IDs, post IDs, permalinks or quotes are committed or shown; authors are only ever handled as
salted hashes on the local machine; `u/name` mentions are masked before any processing; every word-level table that
is committed is filtered against all usernames in the dump and only lists words used by at least 10 different
people; results are aggregates. Files containing post text (the processed tables, the LLM cache, the manual-labelling
sheet) stay in `data/`, which is gitignored. Posts sent to the LLM API carried no identifiers and were truncated to
1,200 characters. The examples above are invented composites.

The repository's first commit (the course project, now in `legacy/`) already contains the raw dumps (Git LFS),
a cleaned CSV with post IDs and text, and notebook outputs; this history was not rewritten.

## Reproduce

```bash
# Python 3.14 (stdlib zstd), e.g. the `Training-env-torch` conda env; or pip install -r requirements.txt
# (+ zstandard on Python < 3.14)
echo "NVIDIA_KEY=..." > .env          # only needed for new LLM labels; labels are cached in data/cache/
python run_pipeline.py                # fetches the raw dumps if missing (~237 MB from this repo's Git LFS,
                                      # SHA-256 checked), then everything else: ~30 min CPU (+ API time on a fresh run)
python -m pytest -q tests             # unit tests (also run by GitHub Actions on every push)
python -m src.langtag "ana mesh 3aref, I feel so tired والله"   # try the language tagger on any text
```

The pipeline runs `data -> ingest -> tagger -> tag -> lexicon -> sample -> llm -> models -> analysis -> figures ->
report` and skips (with a message) any stage whose inputs are missing. Two steps need a person:

1. **Manual labels.** Open `data/labeling/label_tool.html` in a browser, label the 200 posts, or as many as you can (keys 1/2/3, about an
   hour), export `manual_labels_200_filled.csv` into `data/labeling/`, then `python run_pipeline.py --from models`.
2. **Model scores.** Open
   [`notebooks/colab_model_scores.ipynb`](https://colab.research.google.com/github/Mohamed-Yossri/Analyzing-_rEgypt/blob/main/notebooks/colab_model_scores.ipynb)
   in Colab (T4 GPU, *Run all*, ~10 min), put the downloaded `model_scores_by_text.csv.gz` in `data/cache/`, then
   `python run_pipeline.py --from models`. (Or `pip install transformers` and run locally.)

LLM labels are cached locally, so reruns reproduce the same tables. A fresh run against the API may differ
slightly: the model is deterministic in principle (temperature 0) but the provider can change.

## Repository layout

```
src/            pipeline code (data, ingest, tagger, lexicon, sampling, LLM labels, sentences, model gap,
                analysis, figures, report)
src/lexicons/   tagger word lists and the trilingual loneliness/distress lexicon (with source = seed / expansion)
results/        aggregate tables and figures (no text, no identifiers) + HEADLINE.md
notebooks/      Colab notebook for the classifier scores
tests/          unit tests (synthetic strings only)
docs/           labelling guide
data/           local only, gitignored: raw dumps, processed tables, caches, labelling files
legacy/         the original course project (December 2024)
```

## Next steps

- Add a second human annotator and more Arabic-script and mixed posts: with 200 labels from one person the
  Arabic-script result is suggestive (+14 points, interval including zero) but not settled.
- Treat the labeller as part of the study: evaluate LLM labellers per language and per script before using them to
  measure distress in mixed-language text.
- Revisit the within-post question with better segmentation (clause-level, script-aware), since segment length
  explained the raw sentence-level difference.
- Ask why loneliness differs from other distress: is loneliness written in the forum's default language because it
  is addressed to strangers ("anyone want to talk?"), while despair is written for oneself?
- Classify replies (supportive / dismissive / advice) to ask whether people writing in Arabic receive different
  support than people writing in English.
- Test the same questions on a corpus where Arabizi is common (e.g. Egyptian Facebook comments).
- Extend the model-gap test to a multilingual model, and train a small multilingual detector on the LLM labels,
  evaluated against the manual labels per language group.

## Credit

This repository started as a team project for the *Social Data Analytics* course (Faculty of Computer and Data
Science, Alexandria University, December 2024): a bilingual LDA / VADER / `langdetect` analysis of r/Egypt, preserved
unchanged in [`legacy/`](legacy/). The present study (Mohamed Yossri El-Wally, 2026) rebuilds it around a single
question, with new code throughout. Code was written with the help of Claude (Anthropic), which also produced the
tagger validation labels as noted above.

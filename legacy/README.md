# Legacy: Social Data Analytics course project (Dec 2024)

This folder preserves the original course project that this repository grew out of.
It is kept unchanged for the record; the current study lives in `src/`, `results/` and the
top-level `README.md`.

- **Course:** Social Data Analytics, Faculty of Computer and Data Science, Alexandria University
  (team project, 5 students, submitted December 2024).
- **What it did:** a bilingual (English / Egyptian Arabic) exploration of r/Egypt submissions:
  LDA topics, VADER sentiment, keyword-based event discourse, an author–topic network, and a
  naive sentence-level code-switching ratio using `langdetect`.

| File | What it is |
|---|---|
| `SDA project.pdf` | The course assignment brief |
| `Social_Data_Analytics_Report_With_Code.{docx,pdf}` | The submitted team report |
| `SDA_PROJ.ipynb` | The project notebook (Git LFS) |
| `egypt_analysis.py` | A cleaned-up script version of the analysis |
| `egypt_submissions_cleaned.csv` | The cleaned submissions table used by the course project. Some rows are mis-parsed and it contains invalid UTF-8; the new pipeline does **not** use it and reads the raw dumps instead. |

Known limitations that motivated the rebuild: `langdetect` cannot recognise Franco-Arabic
(Arabizi), sentence-level language detection hides within-sentence switching, and VADER is
English-only, so Arabic and Arabizi posts were effectively scored as neutral.

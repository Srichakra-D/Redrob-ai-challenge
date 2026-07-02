---
title: Redrob Candidate Ranker
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.19.0
app_file: app.py
pinned: false
---

# Redrob Candidate Ranker

This repository contains a Gradio app and deterministic ranking pipeline for the
Redrob AI challenge. The app ranks candidate profiles against the bundled Senior
AI Engineer job description and returns a downloadable submission CSV.

## App Usage

Run locally:

```bash
pip install -r requirements.txt
python app.py
```

Open the Gradio URL, upload a candidate file, and click `Run Ranking`.

Supported upload formats:

- `.jsonl`: one candidate object per line.
- `.json`: a list of candidate objects, one candidate object, or an object with a
  `candidates` list.

If no file is uploaded, the app ranks
`India_runs_data_and_ai_challenge/sample_candidates.json`.

Output behavior:

- Uploaded file: up to 100 ranked rows.
- Bundled sample: up to 50 ranked rows.
- The app preserves the existing hard gates, so it may return fewer rows when
  fewer candidates are eligible.
- The downloadable CSV columns are exactly `candidate_id,rank,score,reasoning`.

Generated CSV files are written to a temporary app output directory. They are not
deleted immediately after generation because Gradio needs the file for browser
download. Old app-generated CSV files are cleaned after 60 minutes.

## Deployment Notes

The full challenge dataset and precomputed artifacts are intentionally not part
of the Space:

- `India_runs_data_and_ai_challenge/candidates.jsonl`
- `artifacts/`

Users provide their own candidate JSON or JSONL file at runtime. This keeps the
Space lightweight and avoids committing large local files.

## Ranking Pipeline

The `solution/` package contains the ranking system:

- `jd_parser.py` reads `.docx`, `.txt`, or `.md` job descriptions and derives a
  structured requirement spec.
- `requirement_spec.py` validates the structured JD requirement spec.
- `candidate_features.py` extracts career, skill, behavior, logistics, and
  integrity evidence from raw candidate records.
- `integrity_checks.py` detects chronology, profile consistency, and high-risk
  data issues.
- `text_features.py` builds career-weighted candidate text and lightweight
  lexical similarity features.
- `ranker.py` applies the parsed JD spec, hard-gates integrity/disqualifier
  failures, and writes a ranked CSV.

The ranker enforces a career-evidence floor: semantic text overlap and listed
skills alone cannot make a candidate eligible without JD-relevant technical
career evidence. Seniority and role-title alignment are bounded ordering
signals; they do not bypass the evidence floor.

## CLI Usage

The original CLI path is still available for local full-dataset runs when the
ignored dataset or precomputed features are present.

Precompute candidate features:

```bash
python3 -m solution.precompute \
  --candidates India_runs_data_and_ai_challenge/candidates.jsonl \
  --out artifacts/solution/candidate_features.jsonl
```

Rank for the bundled JD:

```bash
python3 -m solution.ranker \
  --jd India_runs_data_and_ai_challenge/job_description.docx \
  --features artifacts/solution/candidate_features.jsonl
```

Validate a generated CSV:

```bash
python3 -m solution.validate_output \
  --submission solution/submission.csv \
  --features artifacts/solution/candidate_features.jsonl
```

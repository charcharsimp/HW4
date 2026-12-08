# START HERE: where to find each submission item

Project: predicting run vs. pass in the NFL (HW 4). Everything needed is in this folder.

| What you are looking for | Where it is |
|---|---|
| **Webpage** (open in a browser) | `docs/index.html` (public URL is on the Canvas submission) |
| **Instructions to reproduce the results** | `README.md`, section "Reproduce the results" (two commands) |
| **Source code: main program** | `run_experiment.py` (split, tune, evaluate, make figures and numbers) |
| **Source code: data, models, metrics, figures** | `src/data.py`, `src/models.py`, `src/evaluate.py`, `src/figures.py` |
| **Source code: builds the webpage from the results** | `build_site.py` |
| **Source code: predict one situation** | `predict.py` |
| **Evaluation data** (cleaned plays, incl. the held-out 2024-2025 test seasons) | `data/processed/plays_cleaned.csv.gz`, with `data/processed/plays_cleaned.report.json` |
| **Test cases** | `tests/` (run `python -m unittest discover -s tests -v`; 95 tests, no internet needed) |
| **Results behind every number and figure on the page** | `results/results.json`, `results/test_metrics.csv`, `results/slices.csv`, `results/figures/` |
| **Where the raw data comes from** | nflverse / nflfastR, <https://github.com/nflverse/nflfastR> (downloaded automatically by Option B in the README) |
| **Libraries needed** | `requirements.txt` |
| **Transcript of the AI-assisted work session** | `transcript/Conversation-transcript.pdf` |

## Quickest way to reproduce (offline, about 1 minute)

```bash
pip install -r requirements.txt
python run_experiment.py --use-processed
python build_site.py
python -m unittest discover -s tests
```

This reads the included evaluation data, so no download or internet is needed. The numbers it
writes to `results/results.json` are the ones shown on the webpage.

No API keys or secrets are used anywhere.

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status

This is a scaffold: every function in `bench/` currently raises `NotImplementedError("TODO")`, and the README goals are all unchecked. `.github/workflows/eval.yml` is a placeholder that only echoes "TODO". There are no tests and no lint config yet.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # ragas, deepeval, pydantic, numpy, scipy, pandas, python-dotenv
cp .env.example .env              # only OPENAI_API_KEY is listed
```

The README documents these entry points, but neither exists yet: there is no `bench/run.py` or `bench/__main__.py`, and no `rag_app` system module.

```bash
python -m bench.run --dataset data/golden_v1.jsonl --system rag_app
python -m bench.compare runs/run_a.json runs/run_b.json
```

`bench/runner.py` is the runner module. The README's `bench.run` would need a new file or a rename. `bench/compare.py` also has no `__main__` CLI yet.

## Architecture

The pipeline runs a system over a dataset, scores the outputs, and compares runs. The pieces are meant to chain:

- `bench/datasets.py`: `TestCase` (pydantic: `id`, `question`, optional `reference`, `tags`) and `load_dataset(path)` for JSONL. Datasets are meant to be immutable and versioned (`data/golden_v1.jsonl`; add `golden_v2` rather than editing v1).
- `bench/runner.py`: `run(system, test_cases, cache_dir="runs/cache")` calls `system(test_case.question)`. It should capture the answer, retrieved contexts, latency and tokens. Outputs are cached by (system version, prompt version, input) so re-scoring is free. Keep run outputs as JSON dicts, because `compare` consumes them.
- `bench/scorers.py`: deterministic scorers first (`exact_match`, `retrieval_recall`), then the LLM `judge`. The judge must use a different model family from the system under test, run at temperature 0, and return `{'score', 'reason'}`.
- `bench/calibrate.py`: `agreement()` computes Cohen's kappa between judge scores and about 100 hand labels (`sklearn.metrics.cohen_kappa_score`). `scikit-learn` is not in `requirements.txt` yet.
- `bench/compare.py`: `compare(run_a, run_b)` does a per-example diff with a bootstrap confidence interval on the mean difference.
- CI: the eval workflow should run a smoke suite on pull requests and fail if a metric falls below its threshold.

Data and secrets: `data/raw/*` is gitignored (only `.gitkeep` is kept), as are `.env`, `storage/` and `*.db`. The `runs/` directory is not gitignored yet.

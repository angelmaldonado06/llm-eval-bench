# LLM eval bench

A small harness that turns 'this prompt feels better' into a number you can defend. Run your RAG app over a versioned test set, score it with deterministic checks plus an LLM judge, compare runs, and fail a pull request when quality drops. Portfolio path, step 2 of 5: point it at your RAG app right away.

**RAG type:** Advanced RAG  ·  **Difficulty:** Advanced  ·  **Time:** 2 weekends

## Goals
- [ ] Versioned datasets (inputs, reference answers, tags, difficulty)
- [ ] Task runner with caching so re-scoring is free
- [ ] Scorers: exact match, retrieval recall, and an LLM judge with a written rubric
- [ ] Judge calibration: label 100 examples by hand and report agreement (Cohen's kappa)
- [ ] Run-to-run comparison with confidence intervals
- [ ] A GitHub Action that fails when a score drops below a threshold

## Stretch goals
- [ ] Pairwise comparison with Elo ratings
- [ ] Cost-versus-quality plot to pick the cheapest model that clears the bar
- [ ] Mine hard cases from failed runs into the dataset

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then add your keys
```

## Run
```bash
python -m bench.run --dataset data/golden_v1.jsonl --system rag_app
python -m bench.compare runs/run_a.json runs/run_b.json
```

## Results
Fill this in as you improve the system. Numbers here are what make the project stand out.

| Version | Judge-human agreement (kappa) | Regression detection rate | Cost per run ($) | Suite time (s) |
|---|---|---|---|---|
| baseline |   |   |   |   |

## Design decisions
- Why this loader / splitter / embedding model / store:
- What I tried that did not work:




llm-eval-bench/
├── bench/                  # generic: never mentions a specific app
│   ├── system.py           RAGSystem (abstract), SystemOutput, Chunk
│   ├── datasets.py         TestCase + load_dataset
│   ├── runner.py           Runner
│   ├── judge.py            Judge
│   ├── scorers.py          Scorers (class, owns a Judge)
│   ├── prompts.py          all prompts + JUDGE_PROMPT_VERSION
│   ├── calibrate.py        agreement() (weighted kappa)
│   ├── compare.py          compare()
│   ├── fire_drill.py       fire_drill()
│   └── run.py              CLI: --app, --dataset
│
├── systems/                # the only app-specific code
│   ├── __init__.py         REGISTRY dict + get(app_name)
│   ├── ask_my_pdf.py       AskMyPDF(RAGSystem)
│   └── degraded.py         subclasses for the fire drill
│
├── data/
│   ├── golden_v1.jsonl     never edit again
│   └── calibration/        hand labels
│
├── tests/                  pytest (2.7)
├── helpers/                one-off scripts
├── runs/                   in .gitignore: cache/, run + comparison JSON
├── frontend/               Phase 1 simple page
├── .github/workflows/eval.yml   Phase 2
├── .env.example
├── requirements.txt
└── README.md



From the bench repo folder, run the script with ask-my-pdf's Python:


cd /Users/angelmaldonado/Documents/projects/llm-eval-bench
../ask-my-pdf/.venv/bin/python bench/systems/rag_app.py
# theory-lab

TheoryLab is a small-scale reproduction and extension of the pattern waiting-time experiments in Jun Gao and Shuchao Bi’s [*What Is a Theory Worth to an LLM Solver? Measuring, Inducing, and Merging Theories in Context*](https://arxiv.org/abs/2611.34751) (2026). It tests how supplying a theory affects accuracy and reasoning cost for Qwen3-4B on 30 held-out fair-coin pattern problems. The evaluation focuses on this task and model. The solver sees the target pattern and its assigned context, and exact answers are used for grading. The Python oracle is supplied as text.

## Start with the results

[Results analysis notebook](notebooks/03_results_analysis.ipynb) reads the archived runs and generates the comparison figures on CPU. The experiment notebooks open with saved results and keep inference opt-in.

| Experiment | Notebook | Saved reproduction |
| --- | --- | --- |
| 001 · Theory induction and initial utility | [Theory induction](notebooks/01_theory_induction.ipynb) | [Summary](results/reproductions/exp001_initial/reproduction-01/summary.csv) · [Induction](results/reproductions/exp001_initial/induction-01/induction.json) |
| 002 · Strict JSON evaluation | [Theory utility](notebooks/02_theory_utility.ipynb) | [Summary](results/reproductions/exp002_structured/reproduction-01/summary.csv) |
| 003 · Robustness across seeds and answer-only controls | [Robustness](notebooks/04_robustness.ipynb) | [Across-seed summary](results/reproductions/exp003_robustness/robustness-01/summary_aggregated.csv) · [Oracle failure audit](results/reproductions/exp003_robustness/robustness-01/oracle_failure_audit.csv) |
| 004 · Thinking disabled | [Thinking mode](notebooks/05_no_thinking.ipynb) | [Summary](results/reproductions/exp004_no_thinking/reproduction-01/summary.csv) · [Comparison chart](figures/thinking_mode_comparison.png) |

The archives in `results/reproductions/` include per-example responses, settings, model revision, package versions, and summary tables. Saved configuration paths are relative to the repository for portability. New runs write to `results/raw/`. The original exploratory results are in `results/historical/`.

## Experiments

| | Experiment 001 | Experiment 002 |
| --- | --- | --- |
| Theory induction | Optional standalone run on ten curated examples | Reuses the frozen theory |
| Solver output | `ANSWER: <integer>` with the original case-sensitive regex | Full Pydantic JSON schema in the prompt, followed by strict validation |
| Batch sizes | 4 for baseline, induced and formula. 8 for prose and Python. | 4 for all conditions |
| Historical accuracy, baseline / induced / formula / prose / Python | 0% / 26.7% / 83.3% / 30% / 93.3% | 0% / 60% / 73.3% / 26.7% / 90% |

Experiment 002 uses prompt-based structured generation with post-generation validation. Both experiments score the final answer after the thinking delimiter. They use `Qwen/Qwen3-4B-MLX-4bit`, thinking mode, an 8192-token generation budget, a 32768-token context budget, temperature 0.6, top-p 0.95, top-k 20 and min-p 0.0. Generation is capped by the context remaining after tokenization.

The raw historical induction attempt is archived alongside Experiment 001. The utility benchmarks use the manually compressed theory in [theories/coin_waiting_time.json](theories/coin_waiting_time.json), which retains its longest-overlap approximation.

## Run

`make setup` creates the Python 3.12 Conda environment and installs dependencies. With an active environment, use the CLI directly. Actual inference requires MLX and an accessible Apple Silicon Metal device. Tests and historical analysis run without MLX.

```sh
python -m pytest -q
python -m theory_lab.runner analysis experiments/exp002_structured.yaml --historical

python -m theory_lab.runner induction experiments/exp001_initial.yaml --run-id induction-01 --verbose
python -m theory_lab.runner evaluation experiments/exp002_structured.yaml --run-id smoke --condition baseline --limit 1
python -m theory_lab.runner analysis experiments/exp002_structured.yaml --run-id smoke
```

Repeat `--condition` to select multiple conditions. Omit `--condition` and `--limit` for a full evaluation. Repeat the original evaluation command with the same run ID and options to resume from the last complete batch. Give changed settings or a new induction attempt a fresh run ID. The Makefile exposes `induction`, `evaluation`, `analysis` and a one-example MLX `smoke` target. For example, run `make smoke CONFIG=experiments/exp002_structured.yaml RUN_ID=local`.

Generated runs are written to `results/raw/<experiment>/<run-id>/`. Each run records the resolved configuration, package versions, resolved model revision, and any inference results. Evaluation writes one JSONL file per condition and a consolidated `summary.csv`. Analysis can regenerate the CSV from saved records. Historical results live under `results/historical/` and can be inspected in the notebooks without inference.

## Metrics

Evaluation counts prompt IDs and re-encodes decoded response text for output token counts, as in the notebooks. Experiment 001 uses default tokenizer settings on its thinking and final segments. Experiment 002 counts those segments without special tokens after trimming the final text. Standalone induction retains the stream generator's reported token count.

Amortised latency is batch wall time divided by batch size and measures throughput. Experiment 001's different batch sizes limit direct runtime comparisons. Format failure is measured over all recorded examples and excludes incomplete thinking. Recovery ratio measures the induced improvement over baseline divided by the formula oracle's improvement over baseline. It is unavailable when the three conditions cover different examples or the formula oracle does not improve on the baseline. CSV fields are blank for unavailable values, including median thinking tokens when no answers are correct.

## Experiment 003

[Run the robustness notebook](notebooks/04_robustness.ipynb). It follows the Experiment 001 workflow with setup, a deterministic theory check, evaluation, saved-result analysis, and failure inspection. Set `RUN_EVALUATION = True` to start the notebook run.

Experiment 003 asks how stable each condition is across decoding seeds and whether an explicit rule improves outcomes over answer-only demonstrations. It pins the model revision recorded in the Experiment 002 reproduction and keeps its 30 test problems, five original prompts, strict JSON grading, token budgets, and batch size 4. The new `few_shot_full` condition shows all ten curated training observations. The `few_shot_matched` condition uses the same training pool and minimizes the sum of absolute token-count differences from the Python oracle across the 30 fully formatted prompts. Ties use the lexicographically earliest tuple of original training indices.

```sh
# All seven conditions at seeds 42, 123 and 456. Repeat to resume.
python -m theory_lab.runner evaluation experiments/exp003_robustness.yaml --run-id robustness-01

# Two examples, one condition and one seed, in a separate run.
python -m theory_lab.runner evaluation experiments/exp003_robustness.yaml --run-id robustness-smoke --seed 42 --condition baseline --limit 2

# Regenerate tables and figures without loading MLX.
python -m theory_lab.runner analysis experiments/exp003_robustness.yaml --run-id robustness-01

# Optional MLX check of identical and different seeds on a small batch.
make seed-check CONFIG=experiments/exp003_robustness.yaml

# Inspect failures for a local Experiment 002 run.
python -m theory_lab.runner failure-analysis experiments/exp002_structured.yaml --run-id local-002
```

Experiment 003 saves raw JSONL responses per condition under `seed-<seed>/`, plus `resolved_config.json`, dataset and theory hashes, exact prompt text and token IDs, `metadata.json`, and `few_shot_examples.json`. The analysis produces `summary_by_seed.csv`, `summary_aggregated.csv`, `paired_comparisons.csv`, `confidence_intervals.csv`, `induced_theory_evaluation.csv`, `failure_analysis.csv`, and PNG and PDF figures. Add failure categories in the CSV after reading the raw response identified there. Rerunning analysis preserves those annotations.

Accuracy is summarized across complete seeds. Single-seed accuracy intervals use Wilson intervals, and paired comparisons with one available seed use exact McNemar tests with Holm correction. Repeated-seed comparisons average paired correctness differences across seeds for each problem, then bootstrap problems with 10,000 draws. Intervals are conditional on the evaluated seeds and dataset. Observed reasoning tokens are measured under a fixed budget. Comparisons also report token differences for jointly correct responses. Amortised batch latency measures throughput. When the backend omits termination reasons, reaching the budget is estimated from returned token IDs or re-tokenized output.

## Experiment 004

Experiment 004 reruns Experiment 002 with explicit thinking disabled in the chat template. The model revision, 30 test problems, five prompts, sampling settings, batch sizes, and token budget match Experiment 002. Neither run fixed a decoding seed. No condition answered a test problem correctly with thinking disabled. The Python oracle produced valid JSON on all 30 problems, compared with 27 correct answers in Experiment 002. Disabling the explicit trace does not establish an absence of internal computation.

```sh
python -m theory_lab.runner evaluation experiments/exp004_no_thinking.yaml --run-id local-004
```

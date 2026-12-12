# TheoryLab: Experiment 003 — Robustness and Controlled Evaluation

## Objective

Extend the existing TheoryLab repository to investigate the robustness of theory-assisted reasoning and introduce controlled comparisons against few-shot examples.

Experiment 001 and Experiment 002 are being reproduced. Preserve their configurations, prompts, theories, datasets, historical results and active evaluation outputs.

Implement Experiment 003 without modifying the experimental behaviour of the first two experiments.

## 1. Experimental configuration

Create `experiments/exp003_robustness.yaml`.

Use Experiment 002 as the reference configuration:

- Same model and resolved model revision.
- Same 30 held-out test examples, in the same order.
- Same frozen induced theory and three oracle theories.
- Thinking enabled.
- Maximum generation budget: 8192 tokens.
- Context budget: 32768 tokens.
- Batch size: 4.
- Temperature: 0.6.
- Top P: 0.95.
- Top K: 20.
- Min P: 0.0.
- Same solver instructions and strict Pydantic JSON output validation.

Introduce three decoding seeds: 42, 123 and 456.

Support configurable seeds so that additional repetitions can be added later without code changes.

Do not regenerate datasets or rerun theory induction.

## 2. Experimental conditions

Support the following seven conditions:

1. `baseline`
2. `induced`
3. `oracle_formula`
4. `oracle_prose`
5. `oracle_python`
6. `few_shot_matched`
7. `few_shot_full`

The first five conditions must preserve the exact prompts and theories from Experiment 002.

The Python oracle must be supplied as text and must not be executed by the LLM solver.

## 3. Few-shot controls

Add a new context type for example-based prompting.

Use observations from `data/induction_prompt_train.json`.

The full few-shot condition should receive all ten curated observations, including patterns and expected waiting times, without an explicit mathematical theory.

The matched few-shot condition should receive a deterministic subset whose token count approximately matches the Python oracle condition.

Use the actual tokenizer and fully formatted solver prompt to calculate token counts.

Select the subset using token counts only. Preserve the original training example order and define a deterministic tie-breaking rule. Do not select examples based on test performance.

Persist selected examples, target token count, actual token count and the difference in metadata.

Ensure that no held-out test answers are included in solver prompts.

Describe these controls as answer-only demonstrations, not worked solutions with reasoning traces.

## 4. Reproducible sampling

Extend the existing MLX inference implementation to support an optional decoding seed.

Use `mlx.core.random.seed` and verify that the installed MLX-LM version respects the requested seed during batched sampling.

Use a deterministic seed schedule per batch, derived from the experiment seed and original batch index.

Record the experiment seed, batch seed, batch index and batch composition.

Resuming an interrupted run must preserve the original batch composition and seed.

Do not silently mix results generated using different seeds, configurations or model revisions.

Add an optional smoke test to verify whether repeating an identical seed reproduces the output and whether changing the seed changes the sampled response.

## 5. Experiment orchestration

Extend the existing runner rather than introducing a second CLI.

Support running:

- All conditions across all configured seeds.
- A single seed.
- A single condition.
- A small smoke-test subset.
- Analysis without model inference.
- Resuming interrupted runs.

Retain the existing CLI behaviour for Experiment 001 and Experiment 002.

Use separate seed-specific output directories or files within each experiment run.

Preserve resolved configuration, exact prompts, dataset hashes, theory hashes, model revision, package versions, sampling settings and seed information.

Save one JSONL record per example, condition and seed.

Report progress without printing complete reasoning traces.

## 6. Deterministic theory evaluation

Implement the manually compressed induced formula as a pure Python function.

For a pattern of length n, the induced theory predicts 2**n plus 2**m if a proper matching prefix and suffix of maximum length m exists.

Evaluate this function directly on the ten induction observations and all 30 held-out examples.

Compare its predictions with ground truth and with the LLM solver predictions in the induced condition.

Report:

- Deterministic theory accuracy.
- LLM solver accuracy.
- Solver accuracy when the theory is correct.
- Solver accuracy when the theory is incorrect.
- Counts for all four combinations of theory correctness and solver correctness.
- Cases where the solver produces a correct answer despite an incorrect theory prediction.

Do not modify the original theory.

Treat this as evaluation of the manually compressed rule, rather than automatically verified execution of the original raw model-generated theory.

## 7. Statistical analysis

Implement reusable analysis functions that operate on saved results without importing MLX.

Report per-condition accuracy, average input/output/thinking tokens, amortised latency, thinking completion, schema compliance and budget exhaustion.

Calculate mean, standard deviation, minimum and maximum accuracy across decoding seeds.

Implement paired per-problem correctness comparisons.

For single-seed comparisons, calculate Wilson 95% confidence intervals and exact McNemar tests where appropriate.

For repeated-seed comparisons, calculate paired bootstrap confidence intervals by first averaging correctness across seeds for each problem and then resampling problems.

Do not treat repeated evaluations of the same 30 problems as independent test examples.

Use at least 10,000 bootstrap samples and a fixed bootstrap seed.

Predefine the principal comparisons:

- Induced versus baseline.
- Oracle formula versus baseline.
- Oracle Python versus oracle formula.
- Oracle Python versus oracle prose.
- Oracle Python versus matched few-shot.
- Oracle Python versus full few-shot.

Where multiple significance tests are reported together, apply Holm correction.

Report confidence intervals as conditional on the evaluated seeds and dataset. Do not make claims about variability across all model families or tasks.

## 8. Reasoning efficiency and censoring

Distinguish observed token consumption under a fixed budget from compute required to reach equally accurate solutions.

Record generation termination reasons when available from MLX. Otherwise, clearly label token-budget exhaustion as a proxy.

Calculate reasoning-token and runtime differences for all attempted problems.

Also calculate paired reasoning-token differences restricted to problems solved correctly by both compared conditions.

Return unavailable values when no jointly solved problems exist.

Treat amortised batch latency as a throughput measure, not individual request latency.

Preserve the Experiment 002 token-counting methodology for comparison. If adding exact generated-token-ID counts, store them as separate fields.

## 9. Failure analysis

Generate a failure-analysis CSV containing:

- Experiment and seed.
- Condition.
- Pattern.
- Pattern length.
- Correct matching overlap lengths.
- Expected answer.
- Predicted answer.
- Parse status.
- Thinking completion.
- Token consumption.
- Raw response reference.
- Manually assigned failure category.

Support categories for character counting, substring matching, arithmetic, theory misapplication, incomplete reasoning, output formatting and unknown.

Do not automatically assign semantic failure categories without sufficient evidence. Leave these fields empty or unknown for manual inspection.

Include an independent failure-analysis command for the reproduced Experiment 002 results.

## 10. Result artefacts

Generate:

- `summary_by_seed.csv`
- `summary_aggregated.csv`
- `paired_comparisons.csv`
- `confidence_intervals.csv`
- `induced_theory_evaluation.csv`
- `failure_analysis.csv`
- `few_shot_examples.json`
- `metadata.json`
- Resolved experiment configuration
- Raw per-condition, per-seed JSONL responses

Generate publication-friendly figures showing accuracy across seeds, accuracy versus reasoning tokens, reasoning completion rates and paired correctness.

Figures must be generated entirely from saved results.

## 11. Testing

Add model-free unit tests for:

- Deterministic seed scheduling.
- Checkpoint compatibility and recovery.
- Few-shot context construction.
- Token-budget matching and deterministic tie-breaking.
- Prevention of test-answer leakage.
- Induced formula correctness.
- Per-problem and per-seed aggregation.
- Confidence intervals and paired bootstrap analysis.
- Missing or incomplete runs.
- Backward compatibility with Experiment 001 and Experiment 002.

Keep actual MLX inference tests optional.

## 12. Documentation and deliverables

Update README, requirements, Makefile and the results-analysis notebook as necessary.

Document the research questions, seven experimental conditions, commands, expected outputs and statistical limitations.

Add an implementation report describing changes, assumptions and any deviations from this specification.

Keep the architecture simple and reuse the existing inference, parsing, evaluation, metrics and runner modules.

Do not implement thinking-disabled inference, executable theory induction, counterexample refinement or theory merging in this experiment.

Do not launch the full Experiment 003 benchmark automatically. The user is currently running Experiment 002. Execute only model-free tests unless the user explicitly requests inference.

The experiment is complete when the implementation and tests pass and the user has documented commands to run all seven conditions across three seeds.
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from theory_lab.controls import match_examples
from theory_lab.datasets import induced_prediction, load_dataset
from theory_lab.evaluation import batch_seed, evaluate
from theory_lab.inference import batch_inference
from theory_lab.prompts import build_few_shot_prompt, build_structured_solver_prompt
from theory_lab.robustness_analysis import (
    exact_mcnemar, holm_adjust, induced_evaluation, paired_bootstrap, paired_comparison,
    wilson_interval,
)
from theory_lab.runner import run
from test_inference import FakeTokenizer

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/exp003_robustness.yaml"
OBSERVATIONS = load_dataset(ROOT / "data/induction_prompt_train.json")
THEORIES = json.loads((ROOT / "theories/coin_waiting_time.json").read_text())


class TokenizedTokenizer(FakeTokenizer):
    def apply_chat_template(self, conversation, **kwargs):
        assert kwargs["tokenize"] and kwargs["enable_thinking"]
        return self.encode("chat:" + conversation[0]["content"])


def test_match_examples_by_formatted_length_and_break_ties_by_order():
    observations = OBSERVATIONS[:3]
    patterns = ["HTHTHT", "THHTTH"]
    tokenizer = TokenizedTokenizer()
    # The two two-character, one-digit examples have identical token budgets.
    desired = len(build_few_shot_prompt(patterns[0], observations[1:2]))
    baseline = len(build_structured_solver_prompt(patterns[0], "x"))
    oracle = "x" * (desired - baseline + 1)
    metadata = match_examples(observations, patterns, oracle, tokenizer)
    matched = metadata["few_shot_matched"]
    assert matched["examples"] == observations[1:2]
    assert matched["training_indices"] == [1]
    assert matched["token_differences"] == [0, 0]
    assert metadata["few_shot_full"]["examples"] == observations


def test_few_shot_uses_only_training_answers():
    test = load_dataset(ROOT / "data/test.json")
    for row in test:
        prompt = build_few_shot_prompt(row["pattern"], OBSERVATIONS)
        assert row["pattern"] in prompt
        assert f'Pattern: {row["pattern"]}\nExpected number of tosses:' not in prompt
        assert prompt.count("Expected number of tosses:") == 10
        assert "Reference theory:" not in prompt


def test_seed_schedule_and_resume_preserve_batch_seeds_and_composition(tmp_path):
    data = load_dataset(ROOT / "data/test.json")[:5]
    calls, seeds = [], []

    def generate(model, tokenizer, prompts, **kwargs):
        calls.append(prompts)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return SimpleNamespace(texts=['</think>{"answer":1}'] * len(prompts),
                               finish_reasons=["length"] * len(prompts))

    backend = (None, TokenizedTokenizer(), None)
    settings = dict(batch_size=2, results_dir=tmp_path, show_progress=False,
                    batch_generate_fn=generate, seed_fn=seeds.append)
    with pytest.raises(RuntimeError, match="interrupted"):
        evaluate(data, *backend, experiment_seed=42, **settings)
    with pytest.raises(ValueError, match="Incompatible"):
        evaluate(data, *backend, experiment_seed=123, **settings)
    result = evaluate(data, *backend, experiment_seed=42, **settings)
    expected = [batch_seed(42, index) for index in (0, 1, 1, 2)]
    assert seeds == expected
    assert batch_seed(42, 1) != batch_seed(123, 1)
    assert calls[1] == calls[2]
    assert result["results"][2]["batch_patterns"] == [row["pattern"] for row in data[2:4]]
    assert result["results"][-1]["batch_index"] == 2
    assert result["results"][-1]["budget_exhaustion_method"] == "finish_reason"


def test_induced_rule_and_cases_where_solver_outperforms_it():
    assert induced_prediction("HHH") == 12
    assert induced_prediction("HTHT") == 20
    rows = [
        {"pattern": "HHH", "answer": 14, "expected_answer": 14, "correct": True},
        {"pattern": "HTHT", "answer": 19, "expected_answer": 20, "correct": False},
    ]
    base = [{"pattern": row["pattern"], "answer": row["expected_answer"]} for row in rows]
    report = induced_evaluation(OBSERVATIONS, base, {42: {"induced": rows}})
    summary = report[-1]
    assert summary["solver_only_correct"] == 1
    assert summary["theory_only_correct"] == 1
    assert summary["solver_accuracy_if_theory_wrong"] == 1
    assert any(case.get("correct_despite_wrong_theory") for case in report)


def test_intervals_and_seed_averaging():
    assert wilson_interval(0, 0) == (None, None)
    assert wilson_interval(0, 30) == pytest.approx((0, 0.11351), abs=1e-5)
    assert exact_mcnemar(4, 0) == 0.125
    assert holm_adjust([0.02, 0.05, None, 0.01]) == pytest.approx([0.04, 0.05, None, 0.03])
    assert paired_bootstrap([0.5, 0.5], samples=10000, seed=11) == (0.5, 0.5)

    def rows(outcomes):
        return [{"pattern": p, "correct": value, "thinking_tokens": cost}
                for p, value, cost in zip(("H", "HH"), outcomes, (10, 20))]

    paired = {42: {"a": rows((True, False)), "b": rows((False, True))},
              123: {"a": rows((False, True)), "b": rows((True, False))}}
    result, interval = paired_comparison("a", "b", paired, bootstrap_samples=10000, bootstrap_seed=11)
    assert result["num_problems"] == 2
    assert result["first_only_correct"] == 2
    assert result["jointly_correct_thinking_tokens_difference"] is None
    assert (interval["low_95"], interval["high_95"]) == (0, 0)


def test_seeded_runner_and_offline_analysis_handle_missing_rows(tmp_path, monkeypatch):
    generation_calls = []

    def generate(model, tokenizer, prompts, **kwargs):
        generation_calls.append(prompts)
        return SimpleNamespace(texts=['</think>{"answer":4098}'] * len(prompts))

    def fake_batch_inference(*args, **kwargs):
        return batch_inference(*args, **(kwargs | {"seed_fn": lambda seed: None,
                                                  "batch_generate_fn": generate}))

    monkeypatch.setattr("theory_lab.evaluation.batch_inference", fake_batch_inference)
    backend_calls = []

    def load(settings, revision):
        backend_calls.append(revision)
        return (None, TokenizedTokenizer(), None), revision

    options = dict(results_root=tmp_path, backend_loader=load, figures=False)
    result = run(CONFIG, "evaluation", "test", conditions=["baseline", "induced"],
                 limit=2, seeds=[42, 123], **options)
    directory = tmp_path / "exp003_robustness/test"
    assert len(generation_calls) == 4
    assert len(set(backend_calls)) == 1 and len(backend_calls) == 1
    assert result["summary_aggregated"][0]["mean_accuracy"] == 0.5
    assert result["summary_aggregated"][0]["accuracy_sd"] == 0
    assert result["paired_comparisons"][0]["num_problems"] == 2
    assert result["paired_comparisons"][0]["num_seeds"] == 2

    run(CONFIG, "evaluation", "test", conditions=["baseline", "induced"],
        limit=2, seeds=[42, 123], **options)
    assert len(generation_calls) == 4 and len(backend_calls) == 1
    with pytest.raises(ValueError, match="Incompatible"):
        run(CONFIG, "evaluation", "test", conditions=["baseline", "induced"],
            limit=2, seeds=[42], **options)

    failure_path = directory / "failure_analysis.csv"
    with failure_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    rows[0]["failure_category"] = "arithmetic"
    with failure_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)

    (directory / "seed-123/induced.jsonl").unlink()
    result = run(CONFIG, "analysis", "test", **options)
    missing = [row for row in result["summary_by_seed"]
               if row["seed"] == 123 and row["condition"] == "induced"][0]
    assert missing["num_examples"] == 0 and not missing["complete"]
    assert result["paired_comparisons"][0]["num_seeds"] == 1
    assert result["paired_comparisons"][0]["mcnemar_holm_p"] == 1
    assert result["failure_analysis"][0]["failure_category"] == "arithmetic"


def test_exp003_reuses_reproduction_configuration_and_original_prompts():
    import yaml

    previous = yaml.safe_load((ROOT / "experiments/exp002_structured.yaml").read_text())
    current = yaml.safe_load(CONFIG.read_text())
    assert previous["solver_prompt"] == current["solver_prompt"]
    assert previous["theory"] == current["theory"]
    assert current["model"] == {**previous["model"], "revision": current["model"]["revision"]}
    assert all(current["evaluation"]["conditions"][name] == batch
               for name, batch in previous["evaluation"]["conditions"].items())

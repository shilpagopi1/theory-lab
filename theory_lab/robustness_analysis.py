"""Model-free analysis of repeated, paired solver evaluations."""

import csv
from io import StringIO
from math import comb, sqrt
from pathlib import Path
from random import Random
from statistics import mean, stdev

from .datasets import induced_prediction, matching_lengths
from .evaluation import checkpoint_rows
from .metrics import aggregate_results, recovery_ratio
from .persistence import atomic_write, read_json, read_rows

COMPARISONS = (
    ("induced", "baseline"),
    ("oracle_formula", "baseline"),
    ("oracle_python", "oracle_formula"),
    ("oracle_python", "oracle_prose"),
    ("oracle_python", "few_shot_matched"),
    ("oracle_python", "few_shot_full"),
)
FAILURE_CATEGORIES = (
    "character counting", "substring matching", "arithmetic", "theory misapplication",
    "incomplete reasoning", "output formatting", "unknown",
)


def write_csv(path, rows, fields=()):
    columns = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
    if not columns:
        return
    buffer = StringIO()
    writer = csv.DictWriter(buffer, columns)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, buffer.getvalue())


def wilson_interval(correct, total):
    if total == 0:
        return None, None
    p = correct / total
    z = 1.959963984540054
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    radius = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return max(0, center - radius), min(1, center + radius)


def exact_mcnemar(first_only, second_only):
    total = first_only + second_only
    return min(1, 2 * sum(comb(total, k) for k in range(min(first_only, second_only) + 1))
               / 2**total)


def holm_adjust(pvalues):
    adjusted = [None] * len(pvalues)
    ordered = sorted((p, index) for index, p in enumerate(pvalues) if p is not None)
    running = 0
    for rank, (p, index) in enumerate(ordered):
        running = max(running, min(1, p * (len(ordered) - rank)))
        adjusted[index] = running
    return adjusted


def paired_bootstrap(differences, *, samples, seed):
    if not differences:
        return None, None
    rng = Random(seed)
    count = len(differences)
    distribution = sorted(sum(rng.choices(differences, k=count)) / count for _ in range(samples))

    def percentile(probability):
        offset = (samples - 1) * probability
        lower = int(offset)
        fraction = offset - lower
        upper = min(lower + 1, samples - 1)
        return distribution[lower] * (1 - fraction) + distribution[upper] * fraction

    return percentile(0.025), percentile(0.975)


def _mean_difference(pairs, key):
    values = [a[key] - b[key] for a, b in pairs
              if a.get(key) is not None and b.get(key) is not None]
    return mean(values) if values else None


def paired_comparison(first, second, completed, *, bootstrap_samples, bootstrap_seed):
    paired_seeds = [seed for seed, conditions in completed.items()
                    if first in conditions and second in conditions]
    pairs_by_seed = [
        list(zip(completed[seed][first], completed[seed][second]))
        for seed in paired_seeds
    ]
    if not pairs_by_seed:
        return None, None
    for pairs in pairs_by_seed:
        if any(a["pattern"] != b["pattern"] for a, b in pairs):
            raise ValueError("Paired conditions use different test patterns")
    by_problem = list(zip(*pairs_by_seed))
    if any(len({a["pattern"] for a, _ in pairs}) != 1 for pairs in by_problem):
        raise ValueError("Paired seeds use different test patterns")
    differences = [mean(int(a["correct"]) - int(b["correct"]) for a, b in pairs)
                   for pairs in by_problem]
    pairs = [pair for seed_pairs in pairs_by_seed for pair in seed_pairs]
    both = [(a, b) for a, b in pairs if a["correct"] and b["correct"]]
    first_only = sum(a["correct"] and not b["correct"] for a, b in pairs)
    second_only = sum(b["correct"] and not a["correct"] for a, b in pairs)
    result = {
        "first": first, "second": second, "seeds": ",".join(map(str, paired_seeds)),
        "num_seeds": len(paired_seeds), "num_problems": len(by_problem),
        "accuracy_difference": mean(differences),
        "both_correct": len(both), "first_only_correct": first_only,
        "second_only_correct": second_only,
        "neither_correct": len(pairs) - len(both) - first_only - second_only,
        "thinking_tokens_difference": _mean_difference(pairs, "thinking_tokens"),
        "jointly_correct_thinking_tokens_difference": _mean_difference(both, "thinking_tokens"),
        "amortized_latency_difference": _mean_difference(pairs, "amortized_latency"),
        "mcnemar_exact_p": exact_mcnemar(first_only, second_only)
        if len(paired_seeds) == 1 else None,
    }
    interval = None
    if len(paired_seeds) > 1:
        low, high = paired_bootstrap(differences, samples=bootstrap_samples, seed=bootstrap_seed)
        interval = {
            "first": first, "second": second, "seeds": result["seeds"],
            "num_problems": len(by_problem), "estimate": mean(differences),
            "method": "paired problem bootstrap", "low_95": low, "high_95": high,
        }
    return result, interval


def induced_evaluation(observations, test, by_seed):
    records = []
    for split, examples in (("induction", observations), ("test", test)):
        predictions = {row["pattern"]: induced_prediction(row["pattern"]) for row in examples}
        for example in examples:
            pattern, expected = example["pattern"], example["answer"]
            records.append({
                "row_type": "theory_case", "dataset": split, "pattern": pattern,
                "expected_answer": expected, "theory_prediction": predictions[pattern],
                "theory_correct": predictions[pattern] == expected,
            })
        records.append({
            "row_type": "theory_summary", "dataset": split, "num_examples": len(examples),
            "theory_accuracy": mean(predictions[row["pattern"]] == row["answer"] for row in examples),
        })
    for seed, conditions in by_seed.items():
        rows = conditions.get("induced", [])
        if not rows:
            continue
        cells = {(a, b): 0 for a in (False, True) for b in (False, True)}
        for row in rows:
            prediction = predictions[row["pattern"]]
            theory_correct = prediction == row["expected_answer"]
            solver_correct = row["correct"]
            cells[theory_correct, solver_correct] += 1
            records.append({
                "row_type": "solver_case", "dataset": "test", "seed": seed,
                "pattern": row["pattern"], "expected_answer": row["expected_answer"],
                "theory_prediction": prediction, "theory_correct": theory_correct,
                "solver_prediction": row["answer"], "solver_correct": solver_correct,
                "correct_despite_wrong_theory": solver_correct and not theory_correct,
            })
        both, theory_only = cells[True, True], cells[True, False]
        solver_only, neither = cells[False, True], cells[False, False]
        total = len(rows)
        records.append({
            "row_type": "solver_summary", "dataset": "test", "seed": seed, "num_examples": total,
            "theory_accuracy": (both + theory_only) / total,
            "solver_accuracy": (both + solver_only) / total,
            "solver_accuracy_if_theory_correct": both / (both + theory_only) if both + theory_only else None,
            "solver_accuracy_if_theory_wrong": solver_only / (solver_only + neither) if solver_only + neither else None,
            "both_correct": both, "theory_only_correct": theory_only,
            "solver_only_correct": solver_only, "neither_correct": neither,
        })
    return records


FAILURE_FIELDS = (
    "experiment", "seed", "condition", "pattern", "pattern_length", "matching_overlap_lengths",
    "expected_answer", "predicted_answer", "parse_status", "thinking_completed", "input_tokens",
    "output_tokens", "thinking_tokens", "final_tokens", "generated_token_ids_count",
    "generation_budget", "budget_exhausted", "raw_response_reference", "failure_category",
)


def write_failure_analysis(directory, experiment, sources):
    path = directory / "failure_analysis.csv"
    previous = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            previous = {
                (row["raw_response_reference"], row["pattern"]): row["failure_category"]
                for row in csv.DictReader(stream)
            }
    failures = []
    for seed, condition, source, rows in sources:
        for index, row in enumerate(rows, 1):
            if row["correct"]:
                continue
            pattern = row["pattern"]
            reference = f"{source.relative_to(directory).as_posix()}:{index}"
            failures.append({
                "experiment": experiment, "seed": seed, "condition": condition,
                "pattern": pattern, "pattern_length": len(pattern),
                "matching_overlap_lengths": ",".join(map(str, matching_lengths(pattern))),
                "expected_answer": row["expected_answer"], "predicted_answer": row["answer"],
                "parse_status": row.get("parse_status"),
                "thinking_completed": row.get("thinking_completed"),
                "input_tokens": row.get("input_tokens"), "output_tokens": row.get("tokens"),
                "thinking_tokens": row.get("thinking_tokens"), "final_tokens": row.get("final_tokens"),
                "generated_token_ids_count": row.get("generated_token_ids_count"),
                "generation_budget": row.get("generation_budget"),
                "budget_exhausted": row.get("budget_exhausted"),
                "raw_response_reference": reference,
                "failure_category": previous.get((reference, pattern), ""),
            })
    write_csv(path, failures, FAILURE_FIELDS)
    return failures


def analyze_robustness(directory, *, figures=True):
    manifest = read_json(directory / "resolved_config.json")
    dataset = read_json(directory / "datasets.json")
    test = dataset["test"]
    examples = test[:manifest["limit"]]
    expected_count = len(examples)
    conditions = manifest["conditions"]
    sources, per_seed, intervals = [], [], []
    by_seed, complete = {}, {}
    for seed in manifest["selected_seeds"]:
        by_seed[seed], complete[seed] = {}, {}
        for name in conditions:
            source = directory / f"seed-{seed}" / f"{name}.jsonl"
            rows = checkpoint_rows(source, examples, manifest["evaluation"]["conditions"][name])
            if any(row.get("experiment_seed") != seed for row in rows):
                raise ValueError(f"Unexpected seed in {source}")
            by_seed[seed][name] = rows
            if len(rows) == expected_count:
                complete[seed][name] = rows
            sources.append((seed, name, source, rows))
        for name, rows in by_seed[seed].items():
            stats = aggregate_results(rows)
            budgets = [row["budget_exhausted"] for row in rows if row.get("budget_exhausted") is not None]
            ratio = None
            if name == "induced" and all(key in complete[seed]
                                         for key in ("baseline", "induced", "oracle_formula")):
                ratio = recovery_ratio(*(mean(row["correct"] for row in complete[seed][key])
                                         for key in ("baseline", "induced", "oracle_formula")))
            per_seed.append({
                "seed": seed, "condition": name, "complete": len(rows) == expected_count,
                "expected_examples": expected_count, **stats, "recovery_ratio": ratio,
                "budget_exhaustion_rate": mean(budgets) if budgets else None,
                "budget_exhaustion_methods": ",".join(sorted({
                    row["budget_exhaustion_method"] for row in rows if row.get("budget_exhaustion_method")
                })),
            })
            if len(rows) == expected_count:
                low, high = wilson_interval(sum(row["correct"] for row in rows), len(rows))
                intervals.append({
                    "first": name, "second": None, "seeds": str(seed), "num_problems": len(rows),
                    "estimate": stats["accuracy"], "method": "Wilson", "low_95": low, "high_95": high,
                })

    aggregated = []
    metrics = ("accuracy", "avg_input_tokens", "avg_output_tokens", "avg_thinking_tokens",
               "avg_amortized_latency", "thinking_completion_rate", "schema_compliance_rate",
               "format_failure_rate", "budget_exhaustion_rate", "recovery_ratio")
    for name in conditions:
        selected = [row for row in per_seed if row["condition"] == name and row["complete"]]
        aggregate = {"condition": name, "num_complete_seeds": len(selected),
                     "expected_seeds": len(by_seed), "num_problems_per_seed": expected_count}
        for metric in metrics:
            values = [row[metric] for row in selected if row[metric] is not None]
            aggregate[f"mean_{metric}"] = mean(values) if values else None
            if metric == "accuracy":
                aggregate.update(accuracy_sd=stdev(values) if len(values) > 1 else None,
                                 accuracy_min=min(values, default=None),
                                 accuracy_max=max(values, default=None))
        aggregated.append(aggregate)

    comparisons = []
    for a, b in COMPARISONS:
        result, interval = paired_comparison(
            a, b, complete, bootstrap_samples=manifest["analysis"]["bootstrap_samples"],
            bootstrap_seed=manifest["analysis"]["bootstrap_seed"],
        )
        if result is not None:
            comparisons.append(result)
        if interval is not None:
            intervals.append(interval)
    for row, adjusted in zip(comparisons, holm_adjust([row["mcnemar_exact_p"] for row in comparisons])):
        row["mcnemar_holm_p"] = adjusted

    artifacts = {
        "summary_by_seed": per_seed, "summary_aggregated": aggregated,
        "paired_comparisons": comparisons, "confidence_intervals": intervals,
        "induced_theory_evaluation": induced_evaluation(dataset["observations"], test, by_seed),
    }
    for name, records in artifacts.items():
        fields = ()
        if name == "paired_comparisons":
            fields = ("first", "second", "seeds", "num_seeds", "num_problems", "accuracy_difference")
        elif name == "confidence_intervals":
            fields = ("first", "second", "seeds", "num_problems", "estimate", "method", "low_95", "high_95")
        write_csv(directory / f"{name}.csv", records, fields)
    artifacts["failure_analysis"] = write_failure_analysis(directory, manifest["experiment_id"], sources)
    if figures:
        from .robustness_figures import render_figures

        render_figures(directory, per_seed, aggregated, comparisons)
    return artifacts

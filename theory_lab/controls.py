"""Deterministic construction of the answer-only few-shot controls."""

from itertools import combinations
from statistics import mean

from .inference import format_solver_input
from .prompts import build_few_shot_prompt, build_structured_solver_prompt


FEW_SHOT_CONDITIONS = ("few_shot_matched", "few_shot_full")


def match_examples(observations, patterns, oracle, tokenizer, enable_thinking=True):
    """Minimize total absolute prompt-token difference across the given patterns."""
    def length(prompt):
        return len(format_solver_input(prompt, tokenizer, enable_thinking))

    targets = [length(build_structured_solver_prompt(pattern, oracle)) for pattern in patterns]
    best = None
    best_key = None
    full = None
    for size in range(1, len(observations) + 1):
        for indices in combinations(range(len(observations)), size):
            examples = [observations[index] for index in indices]
            actual = [length(build_few_shot_prompt(pattern, examples)) for pattern in patterns]
            differences = [value - target for value, target in zip(actual, targets)]
            key = (sum(map(abs, differences)), indices)
            if best_key is None or key < best_key:
                best_key = key
                best = examples, indices, actual, differences
            if size == len(observations):
                full = examples, indices, actual, differences

    metadata = {"target_condition": "oracle_python", "matching_patterns": list(patterns)}
    for name, (examples, indices, actual, differences) in zip(FEW_SHOT_CONDITIONS, (best, full)):
        metadata[name] = {
            "examples": examples,
            "training_indices": list(indices),
            "target_tokens": targets,
            "actual_tokens": actual,
            "token_differences": differences,
            "mean_target_tokens": mean(targets),
            "mean_actual_tokens": mean(actual),
            "mean_token_difference": mean(differences),
            "mean_absolute_token_difference": mean(map(abs, differences)),
        }
    return metadata

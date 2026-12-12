"""Experiment 003 orchestration used by the shared runner."""

import hashlib
import json
from pathlib import Path

from .controls import FEW_SHOT_CONDITIONS, match_examples
from .datasets import load_dataset, load_datasets
from .evaluation import evaluate
from .inference import check_batch_seed, format_solver_input
from .persistence import directory_lock, read_json, read_rows, write_json
from .prompts import SOLVER_PROMPTS, build_few_shot_prompt
from .robustness_analysis import analyze_robustness


def _persist(path, payload):
    if path.exists():
        if read_json(path) != payload:
            raise ValueError(f"Incompatible run configuration or metadata: {path}")
    else:
        write_json(path, payload)


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def run_robustness(config_path, config, stage, directory, *, conditions, limit,
                   seeds, backend_loader, environment, figures):
    if stage == "analysis":
        if conditions is not None or limit is not None or seeds is not None:
            raise ValueError("Analysis uses the conditions, seeds and limit saved with the run")
        if not (directory / "resolved_config.json").is_file():
            raise FileNotFoundError(directory / "resolved_config.json")
        with directory_lock(directory, ".run.lock"):
            return analyze_robustness(directory, figures=figures)
    if stage not in {"evaluation", "seed-check"}:
        raise ValueError(f"Experiment 003 does not support {stage}")

    configured = config["seeds"]
    selected_seeds = list(configured if seeds is None else seeds)
    if (not configured or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in configured)
            or len(configured) != len(set(configured))):
        raise ValueError("Configure distinct unsigned 32-bit seeds")
    if (not selected_seeds or any(type(seed) is not int or seed not in configured for seed in selected_seeds)
            or len(selected_seeds) != len(set(selected_seeds))):
        raise ValueError("Select distinct seeds defined in the experiment config")
    settings = config["model"]
    revision = settings.get("revision")
    if not revision:
        raise ValueError("Experiment 003 requires the resolved Experiment 002 model revision")
    if stage == "seed-check":
        if len(selected_seeds) < 2 or conditions is not None or limit is not None:
            raise ValueError("Seed check requires at least two seeds and uses its own fixed batch")
        backend, resolved_revision = backend_loader(settings, revision)
        if revision != resolved_revision:
            raise ValueError("Resolved model revision differs from Experiment 002")
        return {**check_batch_seed(backend, selected_seeds[:2]),
                "model_revision": resolved_revision, **environment()}

    for key in ("train_data", "test_data", "theory"):
        config[key] = str((config_path.parent / config[key]).resolve())
    observation_path = (config_path.parent / config["few_shot"]["observations"]).resolve()
    config["few_shot"]["observations"] = str(observation_path)
    train, test = load_datasets(config["train_data"], config["test_data"])
    observations = load_dataset(observation_path)
    if len(observations) != 10 or any(row not in train for row in observations):
        raise ValueError("Few-shot controls require the ten curated training observations")
    theories = read_json(Path(config["theory"]))
    batches = config["evaluation"]["conditions"]
    selected = list(batches) if conditions is None else list(conditions)
    if (not selected or len(selected) != len(set(selected))
            or any(name not in batches or name not in (*theories, *FEW_SHOT_CONDITIONS)
                   for name in selected)):
        raise ValueError("Select distinct conditions defined by the experiment")
    if any(type(batches[name]) is not int or batches[name] <= 0 for name in selected):
        raise ValueError("Condition batch sizes must be positive integers")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("Limit must be a positive integer")
    analysis = config["analysis"]
    if type(analysis["bootstrap_samples"]) is not int or analysis["bootstrap_samples"] < 10000:
        raise ValueError("Configure at least 10,000 bootstrap draws")
    if type(analysis["bootstrap_seed"]) is not int:
        raise ValueError("Configure an integer bootstrap seed")

    examples = test[:limit]
    files = [config[key] for key in ("train_data", "test_data", "theory")] + [str(observation_path)]
    resolved = {
        **config, "conditions": selected, "selected_seeds": selected_seeds, "limit": limit,
        "file_sha256": {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in files},
        "seed_schedule": "sha256_uint32_v1", "record_format": 1,
        "theory_sha256": {name: _digest(value) for name, value in theories.items()},
    }
    datasets = {"observations": observations, "test": test}
    metadata_path = directory / "metadata.json"
    prompts_path = directory / "prompts.json"
    few_shot_path = directory / "few_shot_examples.json"
    token_ids_path = directory / "prompt_token_ids.json"
    backend = (None, None, None)
    with directory_lock(directory, ".run.lock"):
        _persist(directory / "resolved_config.json", resolved)
        _persist(directory / "datasets.json", datasets)
        previous = read_json(metadata_path) if metadata_path.exists() else None
        complete = previous is not None and all(
            len(read_rows(directory / f"seed-{seed}" / f"{name}.jsonl")) == len(examples)
            for seed in selected_seeds for name in selected
        )
        if not complete:
            current = {
                **environment(), "model_revision": revision, "seeds": selected_seeds,
                "seed_schedule": resolved["seed_schedule"], "sampling": settings["sampling"],
                "latency_method": "Batch wall time divided by batch size estimates throughput.",
                "budget_exhaustion": "Finish reason when exposed, otherwise a token-count proxy.",
            }
            if previous is not None:
                if any(previous.get(key) != value for key, value in current.items()):
                    raise ValueError("Runtime, seed schedule or model revision differs from the saved run")
            backend, resolved_revision = backend_loader(settings, revision)
            if revision != resolved_revision:
                raise ValueError("Resolved model revision differs from Experiment 002")
        if few_shot_path.exists():
            demonstrations = read_json(few_shot_path)
        elif any(name in FEW_SHOT_CONDITIONS for name in selected):
            demonstrations = match_examples(
                observations, [row["pattern"] for row in test], theories["oracle_python"],
                backend[1], settings["enable_thinking"],
            )
            _persist(few_shot_path, demonstrations)
        else:
            demonstrations = {}
            _persist(few_shot_path, demonstrations)

        builder = SOLVER_PROMPTS[config["solver_prompt"]]
        prompts = {}
        for name in selected:
            if name in FEW_SHOT_CONDITIONS:
                shots = demonstrations[name]["examples"]
                prompts[name] = [build_few_shot_prompt(row["pattern"], shots) for row in examples]
            else:
                prompts[name] = [builder(row["pattern"], theories[name]) for row in examples]
        _persist(prompts_path, prompts)
        if not complete:
            formatted = {
                name: [list(format_solver_input(prompt, backend[1], settings["enable_thinking"]))
                       for prompt in condition_prompts]
                for name, condition_prompts in prompts.items()
            }
            _persist(token_ids_path, formatted)
            metadata = {**current, "prompt_sha256": _digest(prompts),
                        "prompt_token_ids_sha256": _digest(formatted),
                        "few_shot_sha256": _digest(demonstrations)}
            _persist(metadata_path, metadata)
        else:
            metadata = previous
            if (previous["prompt_sha256"] != _digest(prompts)
                    or previous["few_shot_sha256"] != _digest(demonstrations)
                    or previous["prompt_token_ids_sha256"] != _digest(read_json(token_ids_path))):
                raise ValueError("Saved prompt or demonstration metadata has changed")

        for seed in selected_seeds:
            for name in selected:
                evaluate(
                    examples, *backend, name=name, batch_size=batches[name],
                    max_tokens=config["evaluation"]["max_tokens"],
                    results_dir=directory / f"seed-{seed}", version=config["solver_prompt"],
                    backend_identity=metadata, prompts=prompts[name], experiment_seed=seed,
                    context_window=settings["context_window"], enable_thinking=settings["enable_thinking"],
                )
        return analyze_robustness(directory, figures=figures)

"""Run one stage of a configured experiment."""

import argparse
import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
from io import StringIO
from pathlib import Path
import platform

import yaml

from .datasets import load_dataset, load_datasets
from .evaluation import evaluate
from .induction import induce
from .inference import load_backend
from .metrics import aggregate_results, recovery_ratio
from .persistence import atomic_write, directory_lock, read_json, read_rows, write_json
from .prompts import SOLVER_PROMPTS, build_induction_prompt

HISTORICAL_CONDITIONS = ("baseline", "induced", "oracle_formula", "oracle_prose", "oracle_python")


def _component(value):
    if not value or value in {".", ".."} or Path(value).name != value:
        raise ValueError(f"Invalid path component: {value!r}")
    return value


def _versions():
    packages = {}
    for package in ("mlx", "mlx-lm", "huggingface-hub", "transformers", "tokenizers",
                    "pydantic", "PyYAML", "tqdm"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return packages


def analyze(directory, conditions=None, *, write=True):
    """Summarize saved records without loading data, weights or a tokenizer."""
    directory = Path(directory)
    if conditions is None:
        conditions = read_json(directory / "resolved_config.json")["conditions"]
    summaries = {}
    patterns = {}
    for name in conditions:
        rows = read_rows(directory / f"{name}.jsonl")
        keys = [(row["pattern"], row["expected_answer"]) for row in rows]
        if len(set(pattern for pattern, _ in keys)) != len(keys):
            raise ValueError(f"Duplicate records in {name}")
        patterns[name] = keys
        summaries[name] = aggregate_results(rows)

    comparison = ("baseline", "induced", "oracle_formula")
    ratio = None
    if all(name in summaries for name in comparison):
        baseline, induced, formula = comparison
        if patterns[baseline] == patterns[induced] == patterns[formula]:
            ratio = recovery_ratio(*(summaries[name]["accuracy"] for name in comparison))

    records = [
        {"condition": name, **summary, "recovery_ratio": ratio if name == "induced" else None}
        for name, summary in summaries.items()
    ]
    if write:
        buffer = StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
        atomic_write(directory / "summary.csv", buffer.getvalue())
    return records


def run(config_path, stage, run_id, *, results_root="results/raw", conditions=None,
        limit=None, verbose=False, backend_loader=load_backend, seeds=None, figures=True):
    """Execute one stage. Repeat an evaluation command to resume it."""

    if stage not in {"induction", "evaluation", "analysis", "failure-analysis", "seed-check"}:
        raise ValueError(f"Unknown stage: {stage}")

    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    directory = Path(results_root) / _component(config["experiment_id"]) / _component(run_id)
    if "seeds" in config:
        from .robustness import run_robustness

        return run_robustness(
            config_path, config, stage, directory, conditions=conditions, limit=limit,
            seeds=seeds, backend_loader=backend_loader, figures=figures,
            environment=lambda: {"package_versions": _versions(), "python_version": platform.python_version(),
                                 "platform": platform.platform()},
        )
    if seeds is not None or stage == "seed-check":
        raise ValueError("This experiment does not configure decoding seeds")
    if stage == "failure-analysis":
        from .robustness_analysis import write_failure_analysis

        if not (directory / "resolved_config.json").is_file():
            raise FileNotFoundError(directory / "resolved_config.json")
        with directory_lock(directory, ".run.lock"):
            selected = read_json(directory / "resolved_config.json")["conditions"]
            sources = [(None, name, directory / f"{name}.jsonl",
                        read_rows(directory / f"{name}.jsonl")) for name in selected]
            return write_failure_analysis(directory, config["experiment_id"], sources)

    manifest = directory / "resolved_config.json"

    if stage == "analysis":
        if conditions or limit is not None:
            raise ValueError("Analysis uses the conditions and limit saved with the run")
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        with directory_lock(directory, ".run.lock"):
            return analyze(directory)

    if stage == "induction":
        if "induction" not in config:
            raise ValueError("This experiment has no induction stage")
        if conditions or limit is not None:
            raise ValueError("Induction uses the complete set of curated observations")

    for key in ("train_data", "test_data", "theory"):
        config[key] = str((config_path.parent / config[key]).resolve())

    train, test = load_datasets(config["train_data"], config["test_data"])

    theories = read_json(Path(config["theory"]))
    batches = config["evaluation"]["conditions"]
    selected = list(batches) if conditions is None else list(conditions)
    if (not selected or len(selected) != len(set(selected))
            or any(name not in batches or name not in theories for name in selected)):
        raise ValueError("Select distinct conditions defined by the experiment")
    if any(type(batches[name]) is not int or batches[name] <= 0 for name in selected):
        raise ValueError("Condition batch sizes must be positive integers")
    if limit is not None and limit <= 0:
        raise ValueError("Limit must be positive")
    version_name = config["solver_prompt"]
    prompt_builder = SOLVER_PROMPTS[version_name]

    files = [config[key] for key in ("train_data", "test_data", "theory")]
    induction_config = config.get("induction")
    induction_prompt = None
    if induction_config is not None:
        observations_path = (config_path.parent / induction_config["observations"]).resolve()
        induction_config["observations"] = str(observations_path)
        files.append(str(observations_path))
        observations = load_dataset(observations_path)
        if len(observations) != 10 or any(row not in train for row in observations):
            raise ValueError("Induction requires ten curated training observations")
        induction_prompt = build_induction_prompt(observations)

    resolved = {
        **config,
        "conditions": selected,
        "limit": limit,
        "file_sha256": {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in files},
        "prompt_sha256": hashlib.sha256(
            ((induction_prompt or "") + "".join(
                prompt_builder(row["pattern"], theories[name])
                for name in selected for row in test[:limit]
            )).encode()
        ).hexdigest(),
        "record_format": 1,
    }
    settings = config["model"]
    output_path = directory / "induction.json"
    metadata_path = directory / "metadata.json"

    with directory_lock(directory, ".run.lock"):
        if manifest.exists():
            if read_json(manifest) != resolved:
                raise ValueError(f"Incompatible run configuration: {directory}")
        else:
            write_json(manifest, resolved)

        if stage == "induction" and output_path.exists():
            return read_json(output_path)

        previous = read_json(metadata_path) if metadata_path.exists() else None
        versions = _versions()
        backend = (None, None, None)
        evaluation_complete = stage == "evaluation" and previous is not None and all(
            len(read_rows(directory / f"{name}.jsonl")) == len(test[:limit]) for name in selected
        )
        if not evaluation_complete:
            if previous and previous["package_versions"] != versions:
                raise ValueError("Installed package versions differ from the existing run")
            revision = previous["model_revision"] if previous else None
            backend, resolved_revision = backend_loader(settings, revision)
            if revision and revision != resolved_revision:
                raise ValueError("Resolved model revision differs from the existing run")
            if not previous:
                previous = {
                    "model_revision": resolved_revision,
                    "package_versions": versions,
                    "python_version": platform.python_version(),
                    "platform": platform.platform(),
                    "generation_seed": None,
                    "latency_method": "Batch wall time divided by batch size estimates throughput.",
                    "condition_batch_sizes_differ": len({batches[name] for name in selected}) > 1,
                }
                write_json(metadata_path, previous)

        generation = {
            "context_window": settings["context_window"],
            "enable_thinking": settings["enable_thinking"],
        }
        if stage == "induction":
            return induce(observations, backend, output_path, verbose=verbose,
                          max_tokens=induction_config["max_tokens"], **generation)

        for name in selected:
            evaluate(
                test[:limit], *backend, theory=theories[name], name=name,
                batch_size=batches[name], max_tokens=config["evaluation"]["max_tokens"],
                results_dir=directory, version=version_name, backend_identity=previous,
                **generation,
            )
        return analyze(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("induction", "evaluation", "analysis", "failure-analysis", "seed-check"))
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--results-root", default="results/raw")
    parser.add_argument("--condition", action="append", dest="conditions")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, action="append", dest="seeds")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--verbose", action="store_true", help="Stream induction output")
    parser.add_argument("--historical", action="store_true", help="Read archived results")
    args = parser.parse_args()

    if args.historical:
        if args.stage != "analysis" or args.run_id or args.conditions or args.limit is not None or args.seeds:
            parser.error("--historical requires analysis without run selection")
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        directory = Path("results/historical") / _component(config["experiment_id"])
        records = analyze(directory, HISTORICAL_CONDITIONS, write=False)
        for row in records:
            print(row)
    else:
        if not args.run_id and args.stage != "seed-check":
            parser.error("--run-id is required")
        result = run(args.config, args.stage, args.run_id or "seed-check", results_root=args.results_root,
                     conditions=args.conditions, limit=args.limit, verbose=args.verbose,
                     seeds=args.seeds, figures=not args.no_figures)
        if args.stage == "seed-check":
            print(result)
            return
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        directory = Path(args.results_root) / config["experiment_id"] / args.run_id
        if args.stage == "induction":
            print(f'{result["status"]} — {directory / "induction.json"}')
        elif args.stage == "failure-analysis":
            print(directory / "failure_analysis.csv")
        elif "seeds" in config:
            print(directory / "summary_aggregated.csv")
        else:
            print(directory / "summary.csv")


if __name__ == "__main__":
    main()

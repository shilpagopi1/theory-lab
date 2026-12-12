"""Build solver inputs, score final answers and checkpoint each batch."""

import hashlib
import json
from pathlib import Path

from .inference import MAX_CONTEXT_TOKENS, batch_inference, inference, seed_mlx
from .metrics import aggregate_results
from .parsing import parse_response
from .persistence import atomic_write, directory_lock, read_json, read_rows, write_json
from .prompts import SOLVER_PROMPTS


def _parse_result(result, pattern, tokenizer, version, enable_thinking):
    parsed = parse_response(result["response"], enable_thinking, version=version)
    encode_options = {"add_special_tokens": False} if version == "json_v2" else {}
    result.update(
        pattern=pattern,
        answer=parsed["answer"],
        parse_status=parsed["parse_status"],
        thinking_tokens=(len(tokenizer.encode(parsed["thinking"], **encode_options))
                         if enable_thinking else None),
        final_tokens=len(tokenizer.encode(parsed["final"], **encode_options)),
        thinking_completed=(parsed["parse_status"] != "incomplete_thinking"
                            if enable_thinking else None),
        schema_valid=(parsed["parse_status"] == "valid") if version == "json_v2" else None,
    )
    return result


def solve(pattern, model, tokenizer, sampler, *, theory=None, max_tokens=8192,
          verbose=False, stream_generate_fn=None):
    result = inference(
        SOLVER_PROMPTS["json_v2"](pattern, theory), model, tokenizer, sampler,
        max_tokens=max_tokens, verbose=verbose, stream_generate_fn=stream_generate_fn,
    )
    result["theory_tokens"] = len(tokenizer.encode(theory)) if theory else 0
    result["budget_exhausted"] = result["finish_reason"] == "length"
    return _parse_result(result, pattern, tokenizer, "json_v2", True)


def batch_solve(patterns, model, tokenizer, sampler, *, theory=None, max_tokens=8192,
                batch_generate_fn=None, version="json_v2",
                context_window=MAX_CONTEXT_TOKENS, enable_thinking=True):
    prompts = [SOLVER_PROMPTS[version](pattern, theory) for pattern in patterns]
    results = batch_inference(
        prompts, model, tokenizer, sampler, max_tokens=max_tokens,
        batch_generate_fn=batch_generate_fn, context_window=context_window,
        enable_thinking=enable_thinking,
    )
    return [_parse_result(result, pattern, tokenizer, version, enable_thinking)
            for pattern, result in zip(patterns, results)]


def batch_seed(experiment_seed, batch_index):
    """Derive a stable 32-bit MLX seed from an experiment seed and batch index."""
    encoded = f"{experiment_seed}:{batch_index}".encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big")


def checkpoint_rows(path, examples, batch_size):
    rows = read_rows(path)
    if len(rows) > len(examples) or (len(rows) != len(examples) and len(rows) % batch_size):
        raise ValueError(f"Checkpoint has an unexpected number of records: {path}")
    for row, example in zip(rows, examples):
        if (row["pattern"] != example["pattern"]
                or row["expected_answer"] != example["answer"]
                or row["correct"] is not (row["answer"] == example["answer"])):
            raise ValueError(f"Checkpoint has duplicate, out-of-order or incompatible records: {path}")
    return rows


def evaluate(dataset, model, tokenizer, sampler, *, theory=None, name="baseline",
             batch_size=4, max_tokens=8192, results_dir="results", batch_generate_fn=None,
             show_progress=True, version="json_v2", context_window=MAX_CONTEXT_TOKENS,
             enable_thinking=True, backend_identity=None, prompts=None,
             experiment_seed=None, seed_fn=seed_mlx):
    """Evaluate one condition, preserving order and original batch boundaries."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    if not name or name in {".", ".."} or Path(name).name != name or "\\" in name:
        raise ValueError("name must be a non-empty filename stem")

    examples = list(dataset)
    if len({row["pattern"] for row in examples}) != len(examples):
        raise ValueError("Dataset contains duplicate patterns")
    directory = Path(results_dir)
    result_path = directory / f"{name}.jsonl"
    manifest_path = directory / f"{name}.checkpoint.json"
    if prompts is not None and len(prompts) != len(examples):
        raise ValueError("A saved prompt is required for each example")
    if experiment_seed is not None and prompts is None:
        prompts = [SOLVER_PROMPTS[version](row["pattern"], theory) for row in examples]
    payload = {
        "examples": examples,
        "prompts": prompts if prompts is not None else [
            SOLVER_PROMPTS[version](row["pattern"], theory) for row in examples
        ],
        "batch_size": batch_size,
        "max_tokens": max_tokens,
        "context_window": context_window,
        "enable_thinking": enable_thinking,
        "backend": backend_identity,
        "parser_version": version,
    }
    if experiment_seed is not None:
        payload.update(experiment_seed=experiment_seed, seed_schedule="sha256_uint32_v1")
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    with directory_lock(directory, f".{name}.lock"):
        manifest = {"fingerprint": digest, "format_version": 1}
        if manifest_path.exists():
            if read_json(manifest_path) != manifest:
                raise ValueError(f"Incompatible checkpoint configuration: {result_path}")
        elif result_path.exists():
            raise ValueError(f"Missing checkpoint configuration: {result_path}")
        else:
            write_json(manifest_path, manifest)

        rows = checkpoint_rows(result_path, examples, batch_size)
        if experiment_seed is not None:
            for index, row in enumerate(rows):
                batch_index = index // batch_size
                batch = examples[batch_index * batch_size:(batch_index + 1) * batch_size]
                if (row.get("experiment_seed") != experiment_seed
                        or row.get("batch_index") != batch_index
                        or row.get("batch_seed") != batch_seed(experiment_seed, batch_index)
                        or row.get("batch_patterns") != [example["pattern"] for example in batch]):
                    raise ValueError(f"Incompatible checkpoint seed or batch: {result_path}")
        starts = range(len(rows), len(examples), batch_size)
        if show_progress:
            from tqdm.auto import tqdm

            label = name if experiment_seed is None else f"seed {experiment_seed} · {name}"
            starts = tqdm(starts, desc=label, unit="batch")
        for start in starts:
            batch = examples[start:start + batch_size]
            patterns = [row["pattern"] for row in batch]
            if prompts is None:
                results = batch_solve(
                    patterns, model, tokenizer, sampler,
                    theory=theory, max_tokens=max_tokens, batch_generate_fn=batch_generate_fn,
                    version=version, context_window=context_window, enable_thinking=enable_thinking,
                )
            else:
                batch_index = start // batch_size
                decoding_seed = (batch_seed(experiment_seed, batch_index)
                                 if experiment_seed is not None else None)
                results = batch_inference(
                    prompts[start:start + batch_size], model, tokenizer, sampler,
                    max_tokens=max_tokens, context_window=context_window,
                    enable_thinking=enable_thinking, batch_generate_fn=batch_generate_fn,
                    decoding_seed=decoding_seed, seed_fn=seed_fn,
                )
                for pattern, result in zip(patterns, results):
                    _parse_result(result, pattern, tokenizer, version, enable_thinking)
                    result.update(experiment_seed=experiment_seed, batch_index=batch_index,
                                  batch_seed=decoding_seed, batch_patterns=patterns)
            for example, result in zip(batch, results):
                result["expected_answer"] = example["answer"]
                result["correct"] = result["answer"] == example["answer"]
            rows.extend(results)
            atomic_write(result_path, "".join(json.dumps(row) + "\n" for row in rows))

    return {**aggregate_results(rows), "results": rows}

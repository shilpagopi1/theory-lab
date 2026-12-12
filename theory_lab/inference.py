"""Single- and batched-inference helpers for MLX language models."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from time import perf_counter
from typing import Any, Protocol

from .prompts import build_structured_solver_prompt as build_solver_prompt

MAX_CONTEXT_TOKENS = 32768


class Tokenizer(Protocol):
    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Any: ...

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
    ) -> Sequence[int]: ...


class StreamChunk(Protocol):
    text: str
    generation_tokens: int
    generation_tps: float
    finish_reason: str | None
    peak_memory: float | None


class BatchGeneration(Protocol):
    texts: Sequence[str]


StreamGenerator = Callable[..., Iterable[StreamChunk]]
BatchGenerator = Callable[..., BatchGeneration]


def _token_budget(max_tokens: int, input_tokens: int, context_window: int) -> int:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero")
    if context_window <= 0:
        raise ValueError("context_window must be greater than zero")

    remaining_tokens = context_window - input_tokens
    if remaining_tokens <= 0:
        raise ValueError("The prompt leaves no tokens available in the context window")

    return min(max_tokens, remaining_tokens)


def _stream_generator() -> StreamGenerator:
    from mlx_lm import stream_generate

    return stream_generate


def _batch_generator() -> BatchGenerator:
    from mlx_lm import batch_generate

    return batch_generate


def inference(
    prompt: str,
    model: object,
    tokenizer: Tokenizer,
    sampler: object,
    *,
    max_tokens: int = 8192,
    verbose: bool = False,
    context_window: int = MAX_CONTEXT_TOKENS,
    enable_thinking: bool = True,
    stream_generate_fn: StreamGenerator | None = None,
    preserve_partial: bool = False,
) -> dict[str, Any]:
    """Generate a response for one prompt and return token/runtime metadata."""
    formatted_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    if not isinstance(formatted_prompt, str):
        raise TypeError("The non-tokenized chat template must be a string")

    generate = stream_generate_fn or _stream_generator()
    start = perf_counter()
    input_tokens = len(tokenizer.encode(formatted_prompt))
    token_budget = _token_budget(max_tokens, input_tokens, context_window)
    chunks: list[str] = []
    last_chunk: StreamChunk | None = None

    error = None
    try:
        for chunk in generate(
            model,
            tokenizer,
            prompt=formatted_prompt,
            max_tokens=token_budget,
            sampler=sampler,
        ):
            if verbose:
                print(chunk.text, end="", flush=True)
            chunks.append(chunk.text)
            last_chunk = chunk
    except (Exception, KeyboardInterrupt) as exc:
        if not preserve_partial:
            raise
        error = {"type": type(exc).__name__, "message": str(exc)}

    return {
        "response": "".join(chunks),
        "generation_error": error,
        "input_tokens": input_tokens,
        "tokens": last_chunk.generation_tokens if last_chunk else None,
        "latency": perf_counter() - start,
        "tokens_per_second": last_chunk.generation_tps if last_chunk else None,
        "finish_reason": last_chunk.finish_reason if last_chunk else None,
        "peak_memory": last_chunk.peak_memory if last_chunk else None,
    }


def format_solver_input(prompt, tokenizer, enable_thinking=True):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def seed_mlx(seed):
    import mlx.core as mx

    mx.random.seed(seed)


def batch_inference(
    prompts: Sequence[str],
    model: object,
    tokenizer: Tokenizer,
    sampler: object,
    *,
    max_tokens: int = 8192,
    context_window: int = MAX_CONTEXT_TOKENS,
    enable_thinking: bool = True,
    batch_generate_fn: BatchGenerator | None = None,
    decoding_seed: int | None = None,
    seed_fn=seed_mlx,
) -> list[dict[str, Any]]:
    """Generate responses for a batch of prompts and report batch timings."""
    if not prompts:
        return []

    formatted_prompts = [format_solver_input(prompt, tokenizer, enable_thinking)
                         for prompt in prompts]
    generate = batch_generate_fn or _batch_generator()
    start = perf_counter()
    input_tokens = [len(prompt) for prompt in formatted_prompts]
    token_budget = _token_budget(
        max_tokens,
        max(input_tokens),
        context_window,
    )
    options = {}
    if decoding_seed is not None:
        seed_fn(decoding_seed)
        if batch_generate_fn is None:
            from inspect import signature

            if "return_token_ids" in signature(generate).parameters:
                options["return_token_ids"] = True
    output = generate(
        model,
        tokenizer,
        formatted_prompts,
        max_tokens=token_budget,
        sampler=sampler,
        verbose=False,
        **options,
    )
    elapsed = perf_counter() - start

    if len(output.texts) != len(prompts):
        raise RuntimeError(
            f"Batch generation returned {len(output.texts)} responses "
            f"for {len(prompts)} prompts"
        )

    results = [
        {
            "response": response,
            "input_tokens": token_count,
            "tokens": len(tokenizer.encode(response)),
            "batch_latency": elapsed,
            "amortized_latency": elapsed / len(prompts),
        }
        for token_count, response in zip(input_tokens, output.texts)
    ]

    if decoding_seed is not None:
        token_ids = getattr(output, "token_ids", None)
        reasons = getattr(output, "finish_reasons", None)
        for index, result in enumerate(results):
            finish_reason = reasons[index] if reasons is not None else None
            token_count = len(token_ids[index]) if token_ids is not None else None
            result.update(
                finish_reason=finish_reason,
                generation_budget=token_budget,
                generated_token_ids_count=token_count,
                budget_exhausted=(finish_reason == "length" if finish_reason is not None
                                  else (token_count if token_count is not None
                                        else result["tokens"]) >= token_budget),
                budget_exhaustion_method=("finish_reason" if finish_reason is not None
                                          else "returned_token_ids_proxy" if token_count is not None
                                          else "retokenized_output_proxy"),
            )
    return results


def check_batch_seed(backend, seeds, *, max_tokens=64):
    """Check repeatability and seed sensitivity on identical batch inputs."""
    first, second = seeds
    prompts = [build_solver_prompt(pattern) for pattern in ("HTHT", "HHHT")]
    outputs = [
        [row["response"] for row in batch_inference(
            prompts, *backend, max_tokens=max_tokens, decoding_seed=seed
        )]
        for seed in (first, first, second)
    ]
    return {
        "seeds": [first, first, second],
        "batch_size": len(prompts),
        "max_tokens": max_tokens,
        "same_seed_reproduced": outputs[0] == outputs[1],
        "different_seed_changed_response": outputs[0] != outputs[2],
    }


def load_backend(settings, revision=None):
    """Load the exact Hugging Face snapshot used by this run."""
    from pathlib import Path

    from huggingface_hub import snapshot_download
    from mlx_lm import load
    from mlx_lm.sample_utils import make_sampler

    snapshot = Path(snapshot_download(
        settings["identifier"],
        revision=revision or settings.get("revision"),
        allow_patterns=["*.json", "*.safetensors", "*.py", "*.tiktoken", "*.txt",
                        "*.model", "*.jinja", "*.yaml"],
    ))
    model, tokenizer = load(str(snapshot))
    sampler = make_sampler(**settings["sampling"])
    return (model, tokenizer, sampler), snapshot.name


def solve(*args, **kwargs):
    """Compatibility entry point for the structured single solver."""
    from .evaluation import solve as solve_pattern

    return solve_pattern(*args, **kwargs)


def batch_solve(*args, **kwargs):
    """Compatibility entry point for the structured batch solver."""
    from .evaluation import batch_solve as solve_patterns

    return solve_patterns(*args, **kwargs)

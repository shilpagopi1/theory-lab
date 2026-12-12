from __future__ import annotations

import re
from dataclasses import dataclass
from types import SimpleNamespace

from theory_lab.evaluation import evaluate
from theory_lab.inference import batch_solve, solve
from theory_lab.parsing import parse_response


class FakeTokenizer:
    def apply_chat_template(
        self,
        conversation,
        *,
        tokenize,
        add_generation_prompt,
        enable_thinking,
    ):
        return conversation[0]["content"]

    def encode(self, text, *, add_special_tokens=True):
        return list(text.encode())


@dataclass
class FakeChunk:
    text: str
    generation_tokens: int = 5
    generation_tps: float = 10.0
    finish_reason: str | None = "stop"
    peak_memory: float | None = 1.0


def test_response_parsing_validates_json_and_strips_terminal_token():
    parsed = parse_response('thought</think>{"answer": 1024}<|im_end|>')
    assert parsed["thinking"] == "thought"
    assert parsed["final"] == '{"answer": 1024}'
    assert parsed["answer"] == 1024
    assert parsed["parse_status"] == "valid"


def test_response_without_thinking_delimiter_has_no_final_answer():
    parsed = parse_response('{"answer": 4}')
    assert parsed["answer"] is None
    assert parsed["final"] == ""
    assert parsed["parse_status"] == "incomplete_thinking"


def test_response_rejects_extra_fields_and_non_positive_answers():
    extra_field = parse_response('</think>{"answer": 4, "extra": true}')
    invalid_answer = parse_response('</think>{"answer": 0}')
    assert extra_field["parse_status"] == "invalid_format"
    assert invalid_answer["parse_status"] == "invalid_format"


def test_single_solve_uses_streaming_generation_and_parses_answer():
    def stream_generate(model, tokenizer, *, prompt, max_tokens, sampler):
        assert "pattern HH" in prompt
        yield FakeChunk('reasoning</think>{"answer": 6}', finish_reason="length")

    result = solve(
        "HH",
        model=object(),
        tokenizer=FakeTokenizer(),
        sampler=object(),
        stream_generate_fn=stream_generate,
    )

    assert result["answer"] == 6
    assert result["pattern"] == "HH"
    assert result["budget_exhausted"]
    assert result["thinking_tokens"] == len(b"reasoning")


def test_batch_solve_parses_each_response():
    def batch_generate(model, tokenizer, prompts, **kwargs):
        responses = []
        for prompt in prompts:
            pattern = re.search(r"pattern ([HT]+)", prompt).group(1)
            answer = {"H": 2, "HT": 4}[pattern]
            responses.append(f'reasoning</think>{{"answer": {answer}}}')
        return SimpleNamespace(texts=responses)

    results = batch_solve(
        ["H", "HT"],
        model=object(),
        tokenizer=FakeTokenizer(),
        sampler=object(),
        batch_generate_fn=batch_generate,
    )

    assert [result["answer"] for result in results] == [2, 4]
    assert [result["thinking_completed"] for result in results] == [True, True]
    assert [result["schema_valid"] for result in results] == [True, True]


def test_evaluate_persists_and_resumes_batch_results(tmp_path):
    calls = []

    def batch_generate(model, tokenizer, prompts, **kwargs):
        calls.append(prompts)
        responses = []
        for prompt in prompts:
            pattern = re.search(r"pattern ([HT]+)", prompt).group(1)
            answer = {"H": 2, "HT": 4}[pattern]
            responses.append(f'reasoning</think>{{"answer": {answer}}}')
        return SimpleNamespace(texts=responses)

    kwargs = {
        "model": object(),
        "tokenizer": FakeTokenizer(),
        "sampler": object(),
        "results_dir": tmp_path,
        "show_progress": False,
        "batch_generate_fn": batch_generate,
    }
    dataset = [
        {"pattern": "H", "answer": 2},
        {"pattern": "HT", "answer": 4},
    ]

    summary = evaluate(dataset, **kwargs)
    resumed_summary = evaluate(dataset, **kwargs)

    assert summary["num_examples"] == 2
    assert summary["accuracy"] == 1
    assert summary["schema_compliance_rate"] == 1
    assert summary["format_failure_rate"] == 0
    assert resumed_summary["num_examples"] == 2
    assert len(calls) == 1
    assert len((tmp_path / "baseline.jsonl").read_text().splitlines()) == 2


def test_thinking_disabled_scores_direct_json():
    class NoThinkingTokenizer(FakeTokenizer):
        def apply_chat_template(self, conversation, **kwargs):
            assert kwargs["enable_thinking"] is False
            return self.encode(conversation[0]["content"])

    results = batch_solve(
        ["HH"], object(), NoThinkingTokenizer(), object(), enable_thinking=False,
        batch_generate_fn=lambda *args, **kwargs: SimpleNamespace(texts=['{"answer": 6}']),
    )
    assert results[0]["answer"] == 6
    assert results[0]["schema_valid"] is True
    assert results[0]["thinking_completed"] is None
    assert results[0]["thinking_tokens"] is None

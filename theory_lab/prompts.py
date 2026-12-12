"""Versioned prompts transcribed from the source notebooks."""

import json

from .parsing import SolverOutput

output_schema = json.dumps(SolverOutput.model_json_schema(), indent=2)


def build_induction_prompt(induction_prompt_train):
    return f"""
A fair coin is repeatedly tossed until a target
pattern appears for the first time.

The following observations contain the target
patterns and their expected waiting times:

{induction_prompt_train}

Discover a mathematical rule that predicts
the expected waiting time for any target pattern.

Instructions:
- Identify the simplest rule consistent with the data.
- Test your hypothesis against the observations.
- Reject hypotheses that contradict the data.
- Do not attempt a formal mathematical proof.
- If an exact rule cannot be found, return a partial rule.

Return only:
1. The mathematical rule.
2. Definitions of variables.
3. Three examples verifying the rule.

Keep the final answer under 300 words.
"""


def build_initial_solver_prompt(pattern, theory=None):
    context = (
    f"""
    Use the following theory directly to solve the problem.
    Do not re-derive or prove the theory.
{4 * " "}
    Theory:
    {theory}
    """
        if theory else ""
    )

    return f"""
{context}
A fair coin is repeatedly tossed until the
pattern {pattern} appears for the first time.

What is the expected number of tosses?

End your response with:
ANSWER: <integer>
"""


def build_structured_solver_prompt(pattern, theory=None):
    context = (
        f"Reference theory:\n{theory}\n\n"
        if theory else ""
    )

    return _structured_prompt(pattern, context)


def build_few_shot_prompt(pattern, observations):
    examples = "\n".join(
        f'Pattern: {row["pattern"]}\nExpected number of tosses: {row["answer"]}'
        for row in observations
    )
    context = f"Reference examples (answers only):\n{examples}\n\n"
    return _structured_prompt(pattern, context)


def _structured_prompt(pattern, context):
    return f"""
        {context}
{8 * " "}
        A fair coin is repeatedly tossed until the
        pattern {pattern} appears for the first time.
{8 * " "}
        What is the expected number of tosses?
{8 * " "}
        After completing your reasoning, return only
        a JSON object conforming to the following schema:
{8 * " "}
        {output_schema}
{8 * " "}
        Do not include Markdown, explanations or code
        fences in the final answer.
        """


SOLVER_PROMPTS = {
    "regex_v1": build_initial_solver_prompt,
    "json_v2": build_structured_solver_prompt,
}

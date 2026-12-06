"""Full-candidate log-likelihood scoring helpers for classification tasks."""

import collections.abc as c
import math
import typing as t

from .data_models import GenerativeModelOutput
from .enums import TaskGroup
from .exceptions import InvalidBenchmark
from .string_utils import extract_multiple_choice_labels

if t.TYPE_CHECKING:
    from .data_models import DatasetConfig

CANDIDATE_LOGLIKELIHOOD_TASK_GROUPS: frozenset[TaskGroup] = frozenset(
    {TaskGroup.SEQUENCE_CLASSIFICATION, TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION}
)


def is_candidate_loglikelihood_task(dataset_config: "DatasetConfig") -> bool:
    """Return True if the dataset supports full-candidate log-likelihood scoring.

    Args:
        dataset_config:
            The dataset configuration to inspect.

    Returns:
        Whether the dataset is a classification task eligible for candidate
        log-likelihood scoring.
    """
    return dataset_config.task.task_group in CANDIDATE_LOGLIKELIHOOD_TASK_GROUPS


def resolve_candidate_labels(
    prompts: c.Sequence[str], dataset_config: "DatasetConfig"
) -> list[list[str]]:
    """Return ordered candidate prompt labels for each prompt in a batch.

    Args:
        prompts:
            The formatted prompts in the batch.
        dataset_config:
            The dataset configuration defining label mappings.

    Returns:
        A list of candidate label lists, one per prompt.
    """
    default_labels = [
        dataset_config.prompt_label_mapping[lbl]
        for lbl in dataset_config.id2label.values()
    ]
    if dataset_config.task.task_group == TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION:
        return [
            list(
                extract_multiple_choice_labels(
                    prompt=prompt, candidate_labels=default_labels
                )
            )
            for prompt in prompts
        ]
    return [list(default_labels) for _ in prompts]


def split_prompt_and_continuation(prompt: str, candidate: str) -> tuple[str, str]:
    """Split a prompt into a space-trimmed prefix and full prompt+candidate text.

    Keeping ``prefix = prompt.rstrip(" ")`` avoids dangling trailing-space tokens in
    BPE tokenizers while preserving ``prefix + sep + candidate == prompt + candidate``.

    Args:
        prompt:
            The prompt string ending at the answer position.
        candidate:
            The candidate label text to append.

    Returns:
        A tuple ``(prefix, full_text)`` where ``full_text == prompt + candidate``.
    """
    prefix = prompt.rstrip(" ")
    sep = prompt[len(prefix) :]
    return prefix, f"{prefix}{sep}{candidate}"


def extract_prompt_tokens_and_logprobs(
    response: t.Any, expected_text_len: int, max_generated_tokens: int = 0
) -> tuple[list[str], list[float | None]]:
    """Extract echoed prompt tokens and per-token logprobs from a completion response.

    Args:
        response:
            An OpenAI/LiteLLM text completion response produced with ``echo=True`` and
            ``logprobs >= 1``.
        expected_text_len:
            Character length of the input string that was echoed.
        max_generated_tokens (optional):
            Number of generated tokens requested (0 normally, or 1 if falling back on
            endpoints that reject ``max_tokens=0``). Used only when ``text_offset`` is
            omitted by the server.

    Returns:
        Tuple ``(tokens, token_logprobs)`` covering only the echoed input text.

    Raises:
        InvalidBenchmark:
            If the completion response is missing choices or echo logprobs.
    """
    if not getattr(response, "choices", None):
        raise InvalidBenchmark(
            "Candidate log-likelihood scoring received a completion with no choices."
        )
    choice = response.choices[0]
    logprobs_obj = getattr(choice, "logprobs", None)
    if logprobs_obj is None:
        raise InvalidBenchmark(
            "Candidate log-likelihood scoring requires echo logprobs from the "
            "completions endpoint, but `choice.logprobs` was None."
        )

    if isinstance(logprobs_obj, dict):
        tokens = logprobs_obj.get("tokens")
        token_logprobs = logprobs_obj.get("token_logprobs")
        text_offsets = logprobs_obj.get("text_offset")
    else:
        tokens = getattr(logprobs_obj, "tokens", None)
        token_logprobs = getattr(logprobs_obj, "token_logprobs", None)
        text_offsets = getattr(logprobs_obj, "text_offset", None)

    if not tokens or token_logprobs is None or len(tokens) != len(token_logprobs):
        raise InvalidBenchmark(
            "Candidate log-likelihood scoring received malformed echo logprobs."
        )

    str_tokens = [str(tok) for tok in tokens]
    float_logprobs = [float(lp) if lp is not None else None for lp in token_logprobs]

    # When max_tokens=0, the server generates zero completion tokens, so every
    # echoed token belongs to the input text. Never trim by text_offset here,
    # because <bos> prefixes or split multi-byte UTF-8 tokens (e.g. Faroese
    # diacritics in byte-level BPE) can push text_offset past len(text).
    if max_generated_tokens <= 0:
        return str_tokens, float_logprobs

    # For max_tokens > 0 fallbacks, prefer the exact completion token count from
    # response.usage (when populated with prompt_tokens > 0), which is invariant to
    # tokenizer/UTF-8 text_offset drift.
    usage = getattr(response, "usage", None)
    completion_tokens = (
        usage.get("completion_tokens")
        if isinstance(usage, dict)
        else getattr(usage, "completion_tokens", None)
    )
    prompt_tokens = (
        usage.get("prompt_tokens")
        if isinstance(usage, dict)
        else getattr(usage, "prompt_tokens", None)
    )
    if (
        isinstance(completion_tokens, int)
        and completion_tokens >= 0
        and isinstance(prompt_tokens, int)
        and prompt_tokens > 0
    ):
        if completion_tokens == 0:
            return str_tokens, float_logprobs
        if completion_tokens < len(str_tokens):
            return str_tokens[:-completion_tokens], float_logprobs[:-completion_tokens]

    # Fallback when usage is omitted: trim via text_offset or choice.text length.
    if text_offsets is not None and len(text_offsets) == len(str_tokens):
        kept_tokens: list[str] = []
        kept_logprobs: list[float | None] = []
        for tok, lp, off in zip(str_tokens, float_logprobs, text_offsets):
            if off is not None and off >= expected_text_len:
                break
            kept_tokens.append(tok)
            kept_logprobs.append(lp)
        return kept_tokens, kept_logprobs

    if len(str_tokens) > max_generated_tokens:
        choice_text = getattr(choice, "text", None)
        if isinstance(choice_text, str) and len(choice_text) > expected_text_len:
            return (
                str_tokens[:-max_generated_tokens],
                float_logprobs[:-max_generated_tokens],
            )
    return str_tokens, float_logprobs


def extract_vllm_prompt_tokens_and_logprobs(
    raw_output: t.Any,
) -> tuple[list[int], list[float | None]]:
    """Extract prompt token IDs and per-token logprobs from a vLLM RequestOutput.

    Args:
        raw_output:
            A vLLM ``RequestOutput`` generated with ``prompt_logprobs >= 1``.

    Returns:
        Tuple ``(token_ids, token_logprobs)`` for the prompt tokens.

    Raises:
        InvalidBenchmark:
            If ``prompt_token_ids`` or ``prompt_logprobs`` are missing or misaligned.
    """
    token_ids = getattr(raw_output, "prompt_token_ids", None)
    prompt_logprobs = getattr(raw_output, "prompt_logprobs", None)
    if (
        not token_ids
        or prompt_logprobs is None
        or len(prompt_logprobs) < len(token_ids)
    ):
        raise InvalidBenchmark(
            "Candidate log-likelihood scoring requires per-token `prompt_logprobs` "
            "from vLLM, but they were not returned."
        )

    extracted_logprobs: list[float | None] = []
    for idx, token_id in enumerate(token_ids):
        lp_dict = prompt_logprobs[idx]
        if lp_dict is None:
            extracted_logprobs.append(None)
        elif token_id in lp_dict:
            entry = lp_dict[token_id]
            extracted_logprobs.append(
                float(entry.logprob if hasattr(entry, "logprob") else entry)
            )
        else:
            extracted_logprobs.append(None)
    return [int(tid) for tid in token_ids], extracted_logprobs


def compute_continuation_loglikelihood(
    prefix_tokens: c.Sequence[str | int],
    prefix_logprobs: c.Sequence[float | None],
    full_tokens: c.Sequence[str | int],
    full_logprobs: c.Sequence[float | None],
) -> float:
    """Compute exact log P(full | prefix) = log P(full) - log P(prefix).

    Comparing from the first token index where ``full_tokens`` diverges from
    ``prefix_tokens`` remains exact even if BPE merges across the prompt/label
    boundary, while avoiding floating-point cancellation on long shared prefixes.

    Args:
        prefix_tokens:
            Tokens of the space-trimmed prefix.
        prefix_logprobs:
            Per-token log probabilities of the space-trimmed prefix.
        full_tokens:
            Tokens of ``prompt + candidate``.
        full_logprobs:
            Per-token log probabilities of ``prompt + candidate``.

    Returns:
        The exact continuation log-likelihood ``log P(full | prefix)``.

    Raises:
        InvalidBenchmark:
            If either sequence is empty, has no scored continuation tokens, or yields
            a non-finite score.
    """
    if len(full_tokens) == 0 or len(prefix_tokens) == 0:
        raise InvalidBenchmark("Empty token sequence in candidate log-likelihood.")

    shared_len = min(len(prefix_tokens), len(full_tokens))
    diverge = 0
    while diverge < shared_len and prefix_tokens[diverge] == full_tokens[diverge]:
        diverge += 1

    # Position 0 has logprob=None in OpenAI/vLLM echo output; skip if None.
    full_tail = [lp for lp in full_logprobs[diverge:] if lp is not None]
    prefix_tail = [lp for lp in prefix_logprobs[diverge:] if lp is not None]
    if not full_tail:
        raise InvalidBenchmark(
            "No scored continuation tokens found in candidate log-likelihood response."
        )
    score = sum(full_tail) - sum(prefix_tail)
    if not math.isfinite(score):
        raise InvalidBenchmark(f"Non-finite candidate log-likelihood: {score}")
    return score


def build_candidate_loglikelihood_output(
    candidate_scores_per_prompt: c.Sequence[c.Sequence[tuple[str, float]]],
) -> GenerativeModelOutput:
    """Convert per-prompt candidate log-likelihoods into a GenerativeModelOutput.

    Args:
        candidate_scores_per_prompt:
            For each prompt, a sequence of ``(candidate_label, log_likelihood)`` pairs.

    Returns:
        A ``GenerativeModelOutput`` whose ``sequences`` hold the highest-scoring
        candidate label per sample and whose ``scores`` hold all candidates sorted in
        descending log-likelihood order.

    Raises:
        InvalidBenchmark:
            If any sample has no candidate scores.
    """
    sequences: list[str] = []
    scores: list[list[list[tuple[str, float]]]] = []
    for candidate_scores in candidate_scores_per_prompt:
        if not candidate_scores:
            raise InvalidBenchmark("No candidate scores available for sample.")
        ordered = sorted(candidate_scores, key=lambda pair: pair[1], reverse=True)
        sequences.append(ordered[0][0])
        scores.append([ordered])
    return GenerativeModelOutput(sequences=sequences, scores=scores)

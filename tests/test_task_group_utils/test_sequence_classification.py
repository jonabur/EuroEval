"""Tests for per-sample logprob fallback in sequence classification."""

from types import SimpleNamespace

import pytest

from euroeval.data_models import DatasetConfig, GenerativeModelOutput, Task
from euroeval.enums import TaskGroup
from euroeval.exceptions import InvalidBenchmark
from euroeval.languages import FAROESE
from euroeval.task_group_utils.sequence_classification import (
    extract_labels_from_generation,
    get_closest_logprobs_labels,
)
from euroeval.tasks import LA


def _make_dataset_config(*, requires_logprobs: bool = False) -> DatasetConfig:
    task = Task(
        name="synthetic-la",
        task_group=TaskGroup.SEQUENCE_CLASSIFICATION,
        template_dict=LA.template_dict,
        metrics=LA.metrics,
        default_num_few_shot_examples=2,
        default_max_generated_tokens=10,
        requires_logprobs=requires_logprobs,
    )
    return DatasetConfig(
        name="synthetic-la-fo",
        task=task,
        languages=[FAROESE],
        labels=["correct", "incorrect"],
        prompt_label_mapping={"correct": "ja", "incorrect": "nei"},
    )


def test_logprob_extraction_is_invariant_to_other_rows() -> None:
    """An unparseable sibling row must not discard valid logprob predictions."""
    dataset_config = _make_dataset_config()
    model_config = SimpleNamespace(model_id="synthetic/model")

    solo_output = GenerativeModelOutput(
        sequences=["other nei"],
        scores=[[[("other", -0.1), ("ja", -1.0), ("nei", -2.0)]]],
    )
    solo_labels = extract_labels_from_generation(
        input_batch={"prompt": ["p1"]},
        model_output=solo_output,
        dataset_config=dataset_config,
        model_config=model_config,
        first_label_token_mapping=True,
    )

    grouped_output = GenerativeModelOutput(
        sequences=["other nei", ""],
        scores=[[[("other", -0.1), ("ja", -1.0), ("nei", -2.0)]], []],
    )
    grouped_labels = extract_labels_from_generation(
        input_batch={"prompt": ["p1", "p2"]},
        model_output=grouped_output,
        dataset_config=dataset_config,
        model_config=model_config,
        first_label_token_mapping=True,
    )

    assert solo_labels == ["ja"]
    assert grouped_labels == ["ja", "ja"]
    assert [f["sample_index"] for f in grouped_output.failed_instances] == [1]


def test_get_closest_logprobs_labels_returns_none_only_for_unresolvable_rows() -> None:
    """Ambiguous or missing logprobs return None only at those sample indices."""
    result = get_closest_logprobs_labels(
        generation_logprobs=[
            [[("ja", -0.1)]],
            [],
            [[("n", -0.1)]],
            [[("nei", -0.1)]],
        ],
        first_label_token_mapping=True,
        candidate_labels=[
            ["ja", "nei"],
            ["ja", "nei"],
            ["neutralt", "negativt"],
            ["ja", "nei"],
        ],
    )

    assert result == ["ja", None, None, "nei"]


def test_requires_logprobs_raises_if_any_sample_unresolved() -> None:
    """Tasks with requires_logprobs=True still abort when a sample lacks a match."""
    dataset_config = _make_dataset_config(requires_logprobs=True)
    model_config = SimpleNamespace(model_id="synthetic/model")
    output = GenerativeModelOutput(
        sequences=["ja", ""],
        scores=[[[("ja", -0.1)]], []],
    )

    with pytest.raises(InvalidBenchmark):
        extract_labels_from_generation(
            input_batch={"prompt": ["p1", "p2"]},
            model_output=output,
            dataset_config=dataset_config,
            model_config=model_config,
            first_label_token_mapping=True,
        )

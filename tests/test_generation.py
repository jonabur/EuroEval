"""Tests for the `generation` module."""

import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from datasets import Dataset

from euroeval import generation
from euroeval.benchmark_modules.typesafe import TypesafeSystemOneModel
from euroeval.benchmark_modules.zero_shot_classifier import ZeroShotClassifierModel
from euroeval.data_models import GenerativeModelOutput
from euroeval.enums import BatchingPreference, TaskGroup
from euroeval.generation import generate, generate_single_iteration


class TestBPCacheNamespace:
    """Tests that BPC runs use a separate on-disk cache from MCF runs."""

    @pytest.mark.parametrize(
        ("use_bits_per_character", "expected_cache_name"),
        [
            (False, "fake-ds-model-outputs-test.json"),
            (True, "fake-ds-bpc-model-outputs-test.json"),
        ],
        ids=["MCF legacy cache name", "BPC cache name"],
    )
    def test_cache_name_namespaces_bpc_runs(
        self,
        dataset_config_mock: MagicMock,
        model_config_mock: MagicMock,
        use_bits_per_character: bool,
        expected_cache_name: str,
    ) -> None:
        """BPC is namespaced while MCF keeps its legacy cache name.

        Args:
            dataset_config_mock:
                Dataset config mock supplied to the test.
            model_config_mock:
                Model config mock supplied to the test.
            use_bits_per_character:
                Whether to use bits per character in this test case.
            expected_cache_name:
                Expected cache name for this case.
        """
        with patch("euroeval.generation.ModelCache") as mock_cache:
            generate(
                model=MagicMock(),
                datasets=[],
                model_config=model_config_mock,
                dataset_config=dataset_config_mock,
                benchmark_config=_make_benchmark_config(use_bits_per_character),
            )

        assert mock_cache.call_args.kwargs["cache_name"] == expected_cache_name


def _make_benchmark_config(
    use_bits_per_character: bool, use_candidate_loglikelihood: bool = False
) -> MagicMock:
    """Build a minimal BenchmarkConfig stand-in.

    Args:
        use_bits_per_character: Whether to use BPC scoring to flag on the config.
        use_candidate_loglikelihood: Whether to enable candidate log-likelihood scoring.

    Returns:
        A MagicMock with `scoring_method`, `debug`, and `progress_bar` set.
    """
    bc = MagicMock()
    bc.use_bits_per_character = use_bits_per_character
    bc.use_candidate_loglikelihood = use_candidate_loglikelihood
    bc.debug = False
    bc.progress_bar = False
    return bc


@pytest.fixture
def dataset_config_mock() -> MagicMock:
    """A minimal DatasetConfig stand-in with the fields `generate` reads.

    Returns:
        A MagicMock with `name`, `max_generated_tokens`, and `task.task_group` set.
    """
    cfg = MagicMock()
    cfg.name = "fake-ds"
    cfg.max_generated_tokens = 1
    cfg.task.task_group = TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION
    return cfg


@pytest.fixture
def model_config_mock(tmp_path: Path) -> MagicMock:
    """A minimal ModelConfig stand-in pointing at a temporary cache dir.

    Args:
        tmp_path: pytest-supplied per-test temporary directory.

    Returns:
        A MagicMock with `model_id` and `model_cache_dir` set.
    """
    cfg = MagicMock()
    cfg.model_id = "fake-model"
    cfg.model_cache_dir = str(tmp_path)
    return cfg


@pytest.mark.parametrize("progress_bar", [True, False])
def test_single_sample_generation_preserves_predictions_and_progress(
    dataset_config: MagicMock, benchmark_config: MagicMock, progress_bar: bool
) -> None:
    """Single-sample generation retains predictions and honours progress settings.

    Args:
        dataset_config:
            Dataset configuration exercised by the test.
        benchmark_config:
            Benchmark configuration exercised by the test.
        progress_bar:
            Progress bar supplied to the test.
    """
    assert (
        ZeroShotClassifierModel.batching_preference == BatchingPreference.SINGLE_SAMPLE
    )
    assert (
        TypesafeSystemOneModel.batching_preference == BatchingPreference.SINGLE_SAMPLE
    )

    dataset_config = copy.copy(dataset_config)
    benchmark_config = copy.copy(benchmark_config)
    dataset_config.prompt_label_mapping = {}
    dataset_config.bootstrap_samples = True
    benchmark_config.progress_bar = progress_bar
    benchmark_config.use_bits_per_character = False
    benchmark_config.debug = False

    model = MagicMock()
    model.batching_preference = BatchingPreference.SINGLE_SAMPLE
    model.generate.side_effect = lambda inputs: GenerativeModelOutput(
        sequences=["positive"] * len(inputs["text"])
    )
    model.extract_labels_from_generation.return_value = ["positive"]
    cache = MagicMock()
    cache.__contains__.return_value = False
    progress_flags: list[bool] = []

    def track_progress(iterable: object, disable: bool) -> object:
        """Track progress for this test.

        Args:
            iterable:
                Iterable supplied to the test.
            disable:
                Disable supplied to the test.

        Returns:
            The value returned by the test helper.
        """
        progress_flags.append(not disable)
        return iterable

    with patch.object(generation, "get_pbar", side_effect=track_progress):
        generate_single_iteration(
            dataset=Dataset.from_dict(
                {"text": ["first", "second"], "label": ["positive", "positive"]}
            ),
            model=model,
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            cache=cache,
        )

    assert progress_flags == [progress_bar]
    generated_texts = [
        call.kwargs["inputs"]["text"] for call in model.generate.call_args_list
    ]
    assert generated_texts == [["first"], ["second"]]
    assert model.extract_labels_from_generation.call_count == 2
    assert all(
        call.kwargs["model_output"].sequences == ["positive"]
        for call in model.extract_labels_from_generation.call_args_list
    )


def test_compute_final_scores_preserves_fallback_matching_failed_instances() -> None:
    """Extraction failures remain reported even when fallback labels match gold."""
    model = MagicMock()
    model.compute_metrics.return_value = {"mcc": 0.0}
    bc = _make_benchmark_config(use_bits_per_character=False)

    result = generation._compute_final_scores(
        benchmark_config=bc,
        dataset=Dataset.from_dict({"text": ["a", "b"]}),
        dataset_config=MagicMock(),
        model=model,
        all_bpc_scores=[],
        all_preds=["positivt", "positivt"],
        all_predicted_labels=["positive", "positive"],
        ground_truth=["positive", "negative"],
        failed_instances=[
            {"sample_index": 0, "error": "No candidate label found in model output"},
            {"sample_index": 1, "error": "No candidate label found in model output"},
        ],
    )

    assert [f["sample_index"] for f in result["failed_instances"]] == [0, 1]


def test_generate_single_iteration_aligns_dataset_metadata_with_fresh_then_cached(
    dataset_config: MagicMock, benchmark_config: MagicMock
) -> None:
    """Dataset metadata passed to compute_metrics matches fresh-then-cached order."""
    dataset_config = copy.copy(dataset_config)
    benchmark_config = copy.copy(benchmark_config)
    dataset_config.prompt_label_mapping = {}
    dataset_config.bootstrap_samples = True
    benchmark_config.progress_bar = False
    benchmark_config.use_bits_per_character = False
    benchmark_config.debug = False

    # Row 0 is cached, row 1 is fresh, row 2 is cached -> fresh-then-cached is [1, 0, 2]
    ds = Dataset.from_dict(
        {
            "text": ["cached-a", "fresh-b", "cached-c"],
            "label": ["la", "lb", "lc"],
            "function": ["schema-a", "schema-b", "schema-c"],
        }
    )

    model = MagicMock()
    model.batching_preference = BatchingPreference.ALL_AT_ONCE
    model.generate.side_effect = lambda inputs: GenerativeModelOutput(
        sequences=[f"pred-{t}" for t in inputs["text"]]
    )
    model.extract_labels_from_generation.side_effect = (
        lambda **kwargs: list(kwargs["model_output"].sequences)
    )
    captured = {}

    def fake_compute_metrics(model_outputs_and_labels, dataset, benchmark_config):
        captured["preds"] = list(model_outputs_and_labels[0])
        captured["refs"] = list(model_outputs_and_labels[1])
        captured["functions"] = list(dataset["function"])
        return {"tool_calling_accuracy": 1.0}

    model.compute_metrics.side_effect = fake_compute_metrics

    cached_entries = {
        "cached-a": SimpleNamespace(sequence="pred-cached-a", scores=None, bpc_score=None),
        "cached-c": SimpleNamespace(sequence="pred-cached-c", scores=None, bpc_score=None),
    }
    cache = MagicMock()
    cache.__contains__.side_effect = lambda key: key in cached_entries
    cache.__getitem__.side_effect = lambda key: cached_entries[key]

    generate_single_iteration(
        dataset=ds,
        model=model,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
        cache=cache,
    )

    assert captured["preds"] == ["pred-fresh-b", "pred-cached-a", "pred-cached-c"]
    assert captured["refs"] == ["lb", "la", "lc"]
    assert captured["functions"] == ["schema-b", "schema-a", "schema-c"]

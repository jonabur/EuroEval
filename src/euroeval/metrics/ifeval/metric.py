"""IFEval instruction-following metric."""

import collections.abc as c
import logging
import typing as t
from pathlib import Path

from ...logging_utils import log_once
from ...nltk_utils import ensure_nltk_packages
from ..base import Metric
from .constraints import ALL_CONSTRAINTS

if t.TYPE_CHECKING:
    from datasets.arrow_dataset import Dataset

    from ..data_models import BenchmarkConfig, DatasetConfig

logger = logging.getLogger(__name__)


def _loose_variants(response: str) -> list[str]:
    """Return canonical IFEval loose-scoring response variants."""
    lines = response.split("\n")
    r_remove_first = "\n".join(lines[1:]).strip()
    r_remove_last = "\n".join(lines[:-1]).strip()
    r_remove_both = "\n".join(lines[1:-1]).strip()
    base_variants = [response, r_remove_first, r_remove_last, r_remove_both]
    variants: list[str] = []
    for variant in base_variants:
        variants.append(variant)
        variants.append(variant.replace("*", ""))
    return variants


class IFEvalInstructionAccuracy(Metric):
    """Metric for instruction-level or prompt-level accuracy using IFEval methodology."""

    def __init__(
        self,
        *,
        name: str = "instruction_accuracy",
        pretty_name: str = "Instruction Accuracy",
        level: t.Literal["instruction", "prompt"] = "instruction",
        loose: bool = False,
    ) -> None:
        """Initialise the metric."""
        self.downloaded_nltk = False
        self.level = level
        self.loose = loose
        super().__init__(
            name=name,
            pretty_name=pretty_name,
            postprocessing_fn=None,
        )

    def __call__(
        self,
        predictions: c.Sequence,
        references: c.Sequence,
        dataset: "Dataset",
        dataset_config: "DatasetConfig",
        benchmark_config: "BenchmarkConfig",
    ) -> float | None:
        """Calculate IFEval accuracy (strict or loose, instruction or prompt level)."""
        if not self.downloaded_nltk:
            ensure_nltk_packages(Path(benchmark_config.cache_dir))
            self.downloaded_nltk = True

        all_results: list[bool] = []
        for pred, ref in zip(predictions, references):
            response = str(pred)
            supported = [
                (instruction_id, kwargs)
                for instruction_id, kwargs in zip(
                    ref["instruction_id_list"], ref["kwargs"]
                )
                if instruction_id in ALL_CONSTRAINTS
            ]
            for instruction_id in ref["instruction_id_list"]:
                if instruction_id not in ALL_CONSTRAINTS:
                    log_once(
                        f"Skipping unsupported instruction: {instruction_id}",
                        level=logging.WARNING,
                    )

            if not supported:
                continue

            if not response.strip():
                results = [False] * len(supported)
            else:
                candidates = _loose_variants(response) if self.loose else [response]
                results = []
                for instruction_id, kwargs in supported:
                    constraint_function = ALL_CONSTRAINTS[instruction_id]
                    is_following = any(
                        bool(c.strip()) and constraint_function(c, **kwargs)
                        for c in candidates
                    )
                    results.append(is_following)

            if self.level == "prompt":
                all_results.append(all(results))
            else:
                all_results.extend(results)
        return sum(all_results) / len(all_results) if all_results else 0.0


instruction_accuracy = IFEvalInstructionAccuracy(
    name="instruction_accuracy",
    pretty_name="Instruction Accuracy (Strict)",
    level="instruction",
    loose=False,
)
prompt_strict_accuracy = IFEvalInstructionAccuracy(
    name="prompt_strict_accuracy",
    pretty_name="Prompt Accuracy (Strict)",
    level="prompt",
    loose=False,
)
instruction_loose_accuracy = IFEvalInstructionAccuracy(
    name="instruction_loose_accuracy",
    pretty_name="Instruction Accuracy (Loose)",
    level="instruction",
    loose=True,
)
prompt_loose_accuracy = IFEvalInstructionAccuracy(
    name="prompt_loose_accuracy",
    pretty_name="Prompt Accuracy (Loose)",
    level="prompt",
    loose=True,
)

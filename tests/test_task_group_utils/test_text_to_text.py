"""Tests for boundary-whitespace normalisation in text-to-text and LiteLLM completions."""

import litellm

from euroeval.benchmark_modules.litellm import LiteLLMModel
from euroeval.data_models import GenerativeModelOutput
from euroeval.task_group_utils.text_to_text import extract_labels_from_generation


def test_text_to_text_extract_strips_boundary_whitespace() -> None:
    """Leading/trailing ASCII and non-breaking spaces are stripped consistently."""
    output = GenerativeModelOutput(
        sequences=[
            " Rættaður setningur.",
            "\u00a0Rættaður setningur.\n",
            "Rættaður setningur.",
            "",
        ]
    )
    extracted = extract_labels_from_generation(
        input_batch={"prompt": ["p1", "p2", "p3", "p4"]},
        model_output=output,
    )
    assert extracted == [
        "Rættaður setningur.",
        "Rættaður setningur.",
        "Rættaður setningur.",
        "",
    ]


def test_litellm_text_choices_strips_whitespace_like_chat_choices() -> None:
    """Base completion TextChoices matches chat Choices whitespace stripping."""
    chat_resp = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="  hello world \n"))]
    )
    text_resp = litellm.TextCompletionResponse(
        choices=[litellm.litellm.TextChoices(text="  hello world \n")]
    )
    out = LiteLLMModel._create_model_output(
        model_responses=[chat_resp, text_resp],
        model_id="synthetic/model",
    )
    assert out.sequences == ["hello world", "hello world"]

"""Unit tests for full-candidate log-likelihood classification scoring."""

import dataclasses
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from litellm.exceptions import BadRequestError
from litellm.types.utils import Logprobs, TextChoices, TextCompletionResponse

from euroeval.benchmark_modules.litellm import LiteLLMModel
from euroeval.benchmark_modules.vllm import VLLMModel
from euroeval.candidate_loglikelihood import (
    build_candidate_loglikelihood_output,
    compute_continuation_loglikelihood,
    extract_prompt_tokens_and_logprobs,
    extract_vllm_prompt_tokens_and_logprobs,
    is_candidate_loglikelihood_task,
    split_prompt_and_continuation,
)
from euroeval.data_models import BenchmarkConfig, BenchmarkResult, DatasetConfig, ModelConfig
from euroeval.eee_utils import benchmark_result_from_eee_dict, benchmark_result_to_eee_dict
from euroeval.enums import GenerativeType, InferenceBackend, ModelType, TaskGroup
from euroeval.exceptions import InvalidBenchmark, InvalidModel
from euroeval.generation import generate
from euroeval.model_loading import (
    validate_candidate_loglikelihood_backend,
    validate_candidate_loglikelihood_generative_type,
)
from euroeval.result_cache import get_record
from euroeval.task_group_utils.sequence_classification import (
    extract_labels_from_generation,
    get_closest_logprobs_labels,
)


def _make_echo_response(
    text: str,
    tokens: list[str],
    token_logprobs: list[float | None],
    text_offset: list[int] | None = None,
) -> TextCompletionResponse:
    """Create a synthetic LiteLLM TextCompletionResponse with echo logprobs."""
    if text_offset is None:
        offsets: list[int] = []
        pos = 0
        for tok in tokens:
            offsets.append(pos)
            pos += len(tok)
        text_offset = offsets
    choice = TextChoices(
        finish_reason="length",
        index=0,
        text=text,
        logprobs=Logprobs(
            tokens=tokens,
            token_logprobs=token_logprobs,
            text_offset=text_offset,
            top_logprobs=None,
        ),
    )
    return TextCompletionResponse(id="cmpl-test", choices=[choice], model="test-model")


def test_split_prompt_and_continuation_preserves_full_text() -> None:
    """Trailing spaces are moved onto the continuation side without altering text."""
    prompt = "Text: Good day\nSentiment: "
    prefix, full = split_prompt_and_continuation(prompt=prompt, candidate="positive")
    assert prefix == "Text: Good day\nSentiment:"
    assert full == "Text: Good day\nSentiment: positive"
    assert full == prompt + "positive"


def test_compute_continuation_loglikelihood_exact_and_bpe_boundary_merge() -> None:
    """Boundary merges between prefix and continuation still yield exact log P(full|prefix)."""
    # Standard boundary: shared prefix tokens ["A", ":"], continuation [" pos", "itive"]
    score_normal = compute_continuation_loglikelihood(
        prefix_tokens=["A", ":"],
        prefix_logprobs=[None, -0.5],
        full_tokens=["A", ":", " pos", "itive"],
        full_logprobs=[None, -0.5, -1.2, -0.3],
    )
    assert score_normal == pytest.approx(-1.5)

    # Cross-boundary BPE merge: ":" merges with " a" into ": a"
    # log P(full) - log P(prefix) = (-1.1 - 0.2) - (-0.5) = -0.8
    score_merged = compute_continuation_loglikelihood(
        prefix_tokens=["A", ":"],
        prefix_logprobs=[None, -0.5],
        full_tokens=["A", ": a", "bc"],
        full_logprobs=[None, -1.1, -0.2],
    )
    assert score_merged == pytest.approx(-0.8)


def test_extract_prompt_tokens_and_logprobs_trims_generated_token() -> None:
    """When max_tokens=1 fallback generates an extra token, usage or text_offset trims it."""
    text = "Q: hi\nA: yes"
    resp = _make_echo_response(
        text=text + "\n",
        tokens=["Q:", " hi", "\nA:", " yes", "\n"],
        token_logprobs=[None, -1.0, -0.5, -0.2, -2.0],
        text_offset=[0, 2, 5, 8, len(text)],
    )
    tokens, lps = extract_prompt_tokens_and_logprobs(
        response=resp, expected_text_len=len(text), max_generated_tokens=1
    )
    assert tokens == ["Q:", " hi", "\nA:", " yes"]
    assert lps == [None, -1.0, -0.5, -0.2]


def test_extract_prompt_tokens_ignores_drifted_text_offset_for_max_tokens_zero() -> None:
    """<bos> prefixes or multi-byte UTF-8 offset drift never truncate echoed prompt tokens."""
    text = "Svar: a"
    # Simulate <bos> (+5 chars) shifting text_offset past len(text) == 7.
    resp = _make_echo_response(
        text=text,
        tokens=["<bos>", "Svar", ":", " ", "a"],
        token_logprobs=[None, -1.0, -0.5, -0.01, -0.4],
        text_offset=[0, 5, 9, 10, 11],
    )
    tokens, lps = extract_prompt_tokens_and_logprobs(
        response=resp, expected_text_len=len(text), max_generated_tokens=0
    )
    assert tokens == ["<bos>", "Svar", ":", " ", "a"]
    assert lps == [None, -1.0, -0.5, -0.01, -0.4]

    # With max_tokens=1 fallback and usage.completion_tokens=1, drifted offsets
    # still trim only the single generated token.
    resp_gen = _make_echo_response(
        text=text + "\n",
        tokens=["<bos>", "Svar", ":", " ", "a", "\n"],
        token_logprobs=[None, -1.0, -0.5, -0.01, -0.4, -2.0],
        text_offset=[0, 5, 9, 10, 11, 12],
    )
    resp_gen.usage = SimpleNamespace(prompt_tokens=5, completion_tokens=1, total_tokens=6)
    tokens_gen, lps_gen = extract_prompt_tokens_and_logprobs(
        response=resp_gen, expected_text_len=len(text), max_generated_tokens=1
    )
    assert tokens_gen == ["<bos>", "Svar", ":", " ", "a"]
    assert lps_gen == [None, -1.0, -0.5, -0.01, -0.4]


def test_extract_vllm_prompt_tokens_and_logprobs() -> None:
    """vLLM RequestOutput prompt_token_ids and prompt_logprobs are extracted cleanly."""
    raw = SimpleNamespace(
        prompt_token_ids=[1, 10, 20],
        prompt_logprobs=[
            None,
            {10: SimpleNamespace(logprob=-0.4)},
            {20: SimpleNamespace(logprob=-1.1)},
        ],
    )
    tids, lps = extract_vllm_prompt_tokens_and_logprobs(raw)
    assert tids == [1, 10, 20]
    assert lps == [None, -0.4, -1.1]


def test_prefix_overlapping_labels_resolve_uniquely_via_exact_match() -> None:
    """Full candidate scores resolve 'no' uniquely even when 'normal' shares prefix."""
    output = build_candidate_loglikelihood_output(
        candidate_scores_per_prompt=[[("no", -0.5), ("normal", -1.2)]]
    )
    assert output.sequences == ["no"]
    assert output.scores is not None
    labels = get_closest_logprobs_labels(
        generation_logprobs=output.scores,
        first_label_token_mapping=True,
        candidate_labels=[["no", "normal"]],
    )
    assert labels == ["no"]


def test_config_rejects_bpc_and_cll_together(benchmark_config: BenchmarkConfig) -> None:
    """Enabling both BPC and candidate log-likelihood raises InvalidBenchmark."""
    with pytest.raises(InvalidBenchmark, match="cannot both be enabled"):
        dataclasses.replace(
            benchmark_config,
            use_bits_per_character=True,
            use_candidate_loglikelihood=True,
        )


def test_model_loading_validators_for_cll(
    benchmark_config: BenchmarkConfig,
) -> None:
    """Backend and generative type validators allow base LiteLLM/vLLM and reject others."""
    cll_cfg = dataclasses.replace(benchmark_config, use_candidate_loglikelihood=True)

    # Allowed backends
    for backend in (InferenceBackend.LITELLM, InferenceBackend.VLLM):
        mc = MagicMock(spec=ModelConfig)
        mc.inference_backend = backend
        validate_candidate_loglikelihood_backend(mc, cll_cfg)

    # Rejected backend
    mc_bad = MagicMock(spec=ModelConfig)
    mc_bad.inference_backend = InferenceBackend.TRANSFORMERS
    with pytest.raises(InvalidModel, match="LiteLLM or vLLM"):
        validate_candidate_loglikelihood_backend(mc_bad, cll_cfg)

    # Base model allowed; instruction-tuned rejected
    base_model = MagicMock()
    base_model.generative_type = GenerativeType.BASE
    base_model.model_config.model_id = "org/base"
    validate_candidate_loglikelihood_generative_type(base_model, cll_cfg)

    chat_model = MagicMock()
    chat_model.generative_type = GenerativeType.INSTRUCTION_TUNED
    chat_model.model_config.model_id = "org/chat"
    with pytest.raises(InvalidModel, match="base decoder model"):
        validate_candidate_loglikelihood_generative_type(chat_model, cll_cfg)


def test_cache_namespace_uses_cll_only_for_classification(tmp_path) -> None:
    """Classification tasks get '-cll' cache suffix; non-classification tasks do not."""
    model_cfg = MagicMock()
    model_cfg.model_id = "org/model"
    model_cfg.param = None
    model_cfg.model_cache_dir = str(tmp_path)

    bc = MagicMock()
    bc.use_bits_per_character = False
    bc.use_candidate_loglikelihood = True
    bc.debug = False
    bc.progress_bar = False

    cls_ds = MagicMock()
    cls_ds.name = "fake-cls"
    cls_ds.max_generated_tokens = 3
    cls_ds.task.task_group = TaskGroup.SEQUENCE_CLASSIFICATION

    qa_ds = MagicMock()
    qa_ds.name = "fake-qa"
    qa_ds.max_generated_tokens = 32
    qa_ds.task.task_group = TaskGroup.QUESTION_ANSWERING

    assert is_candidate_loglikelihood_task(cls_ds) is True
    assert is_candidate_loglikelihood_task(qa_ds) is False

    with patch("euroeval.generation.ModelCache") as mock_cache:
        generate(
            model=MagicMock(),
            datasets=[],
            model_config=model_cfg,
            dataset_config=cls_ds,
            benchmark_config=bc,
        )
        assert mock_cache.call_args.kwargs["cache_name"] == "fake-cls-cll-model-outputs-test.json"

    with patch("euroeval.generation.ModelCache") as mock_cache:
        generate(
            model=MagicMock(),
            datasets=[],
            model_config=model_cfg,
            dataset_config=qa_ds,
            benchmark_config=bc,
        )
        assert mock_cache.call_args.kwargs["cache_name"] == "fake-qa-model-outputs-test.json"


def test_eee_roundtrip_and_result_cache_isolation(
    benchmark_config: BenchmarkConfig,
) -> None:
    """EEE serialization preserves use_candidate_loglikelihood and result_cache separates modes."""
    result_free = BenchmarkResult(
        dataset="fake-cls",
        task="sentiment-classification",
        languages=["fo"],
        model="org/base",
        results={"raw": [], "total": {}},
        num_model_parameters=100,
        max_sequence_length=1024,
        vocabulary_size=32000,
        merge=False,
        generative=True,
        generative_type="base",
        few_shot=True,
        validation_split=True,
        use_bits_per_character=False,
        use_candidate_loglikelihood=False,
    )
    result_cll = result_free.model_copy(update={"use_candidate_loglikelihood": True})

    eee = benchmark_result_to_eee_dict(result_cll)
    assert eee["eval_library"]["additional_details"]["use_candidate_loglikelihood"] == "true"
    restored = benchmark_result_from_eee_dict(eee)
    assert restored.use_candidate_loglikelihood is True

    mc = MagicMock(spec=ModelConfig)
    mc.model_id = "org/base"
    mc.revision = "main"
    mc.param = None

    ds = MagicMock(spec=DatasetConfig)
    ds.name = "fake-cls"
    ds.task = MagicMock(task_group=TaskGroup.SEQUENCE_CLASSIFICATION)

    bc_free = dataclasses.replace(
        benchmark_config,
        few_shot=True,
        evaluate_test_split=False,
        use_candidate_loglikelihood=False,
    )
    bc_cll = dataclasses.replace(bc_free, use_candidate_loglikelihood=True)

    assert get_record(mc, ds, bc_free, [result_free]) == result_free
    assert get_record(mc, ds, bc_cll, [result_free]) is None
    assert get_record(mc, ds, bc_cll, [result_free, result_cll]) == result_cll


def test_litellm_generate_candidate_loglikelihood_and_max_tokens_fallback(
    benchmark_config: BenchmarkConfig,
) -> None:
    """LiteLLMModel scores full multi-token candidates and falls back to max_tokens=1."""
    cll_config = dataclasses.replace(
        benchmark_config,
        use_candidate_loglikelihood=True,
        generative_type=GenerativeType.BASE,
        api_base="http://localhost:8000/v1",
        api_key="dummy",
    )
    model_cfg = ModelConfig(
        model_id="hosted_vllm/test-base",
        revision="main",
        param=None,
        task="text-generation",
        languages=[],
        merge=False,
        inference_backend=InferenceBackend.LITELLM,
        model_type=ModelType.GENERATIVE,
        fresh=False,
        model_cache_dir=".",
        adapter_base_model_id=None,
    )
    ds_cfg = MagicMock(spec=DatasetConfig)
    ds_cfg.task = MagicMock(task_group=TaskGroup.SEQUENCE_CLASSIFICATION, requires_logprobs=False)
    ds_cfg.id2label = {0: "negative", 1: "positive"}
    ds_cfg.prompt_label_mapping = {"negative": "negativur", "positive": "positivur"}
    ds_cfg.labels = ["negative", "positive"]

    model = object.__new__(LiteLLMModel)
    model.model_config = model_cfg
    model.dataset_config = ds_cfg
    model.benchmark_config = cll_config
    model.log_metadata = False
    model.generation_kwargs = {}
    model.log_metadata = False
    model.buffer = {"max_concurrent_calls": 4}
    model._parameter_adjustments = set()
    model._max_thinking_budget = None

    prompts = ["Text: A\nKensla: ", "Text: B\nKensla: "]

    # Synthetic tokenization & logprobs:
    # Prompt A prefers "positivur" (-0.4 vs -2.0); Prompt B prefers "negativur" (-0.3 vs -1.9)
    score_table: dict[str, tuple[list[str], list[float | None]]] = {
        "Text: A\nKensla:": (["Text: A\nKensla", ":"], [None, -0.5]),
        "Text: A\nKensla: negativur": (
            ["Text: A\nKensla", ":", " neg", "ativur"],
            [None, -0.5, -1.1, -0.9],
        ),
        "Text: A\nKensla: positivur": (
            ["Text: A\nKensla", ":", " pos", "itivur"],
            [None, -0.5, -0.3, -0.1],
        ),
        "Text: B\nKensla:": (["Text: B\nKensla", ":"], [None, -0.6]),
        "Text: B\nKensla: negativur": (
            ["Text: B\nKensla", ":", " neg", "ativur"],
            [None, -0.6, -0.2, -0.1],
        ),
        "Text: B\nKensla: positivur": (
            ["Text: B\nKensla", ":", " pos", "itivur"],
            [None, -0.6, -1.0, -0.9],
        ),
    }

    seen_max_tokens: list[int] = []

    async def fake_generate_async(
        model_id: str,
        inputs: list[str],
        max_concurrent_calls: int,
        **kwargs,
    ):
        assert kwargs["echo"] is True
        assert kwargs["logprobs"] == 1
        seen_max_tokens.append(kwargs["max_tokens"])
        if kwargs["max_tokens"] == 0:
            err = BadRequestError(
                message="max_tokens must be at least 1",
                model=model_id,
                llm_provider="openai",
            )
            return [], [(idx, err) for idx in range(len(inputs))]
        successes = []
        for idx, text in enumerate(inputs):
            toks, lps = score_table[text]
            # Append 1 generated token after the echoed text to test trimming
            resp = _make_echo_response(
                text=text + "\n",
                tokens=toks + ["\n"],
                token_logprobs=lps + [-3.0],
                text_offset=[0] * len(toks) + [len(text)],
            )
            successes.append((idx, resp))
        return successes, []

    with patch.object(model, "_generate_async", side_effect=fake_generate_async):
        output = model.generate({"text": prompts})

    assert seen_max_tokens == [0, 1]
    assert output.sequences == ["positivur", "negativur"]
    assert output.scores is not None
    assert output.scores[0][0][0][0] == "positivur"
    assert output.scores[0][0][0][1] == pytest.approx(-0.4)
    assert output.scores[0][0][1][0] == "negativur"
    assert output.scores[0][0][1][1] == pytest.approx(-2.0)
    assert output.scores[1][0][0][0] == "negativur"
    assert output.scores[1][0][0][1] == pytest.approx(-0.3)

    extracted = extract_labels_from_generation(
        input_batch={"prompt": prompts},
        model_output=output,
        dataset_config=ds_cfg,
        model_config=model_cfg,
        first_label_token_mapping=model.buffer["first_label_token_mapping"],
    )
    assert list(extracted) == ["positivur", "negativur"]


def test_vllm_generate_candidate_loglikelihood(
    benchmark_config: BenchmarkConfig,
) -> None:
    """VLLMModel scores full candidates using prompt_logprobs=1."""
    cll_config = dataclasses.replace(
        benchmark_config,
        use_candidate_loglikelihood=True,
        generative_type=GenerativeType.BASE,
    )
    ds_cfg = MagicMock(spec=DatasetConfig)
    ds_cfg.task = MagicMock(task_group=TaskGroup.SEQUENCE_CLASSIFICATION, requires_logprobs=False)
    ds_cfg.id2label = {0: "no", 1: "yes"}
    ds_cfg.prompt_label_mapping = {"no": "nei", "yes": "ja"}

    model = object.__new__(VLLMModel)
    model.benchmark_config = cll_config
    model.dataset_config = ds_cfg
    model.model_config = ModelConfig(
        model_id="org/test-base",
        revision="main",
        param=None,
        task="text-generation",
        languages=[],
        merge=False,
        inference_backend=InferenceBackend.VLLM,
        model_type=ModelType.GENERATIVE,
        fresh=False,
        model_cache_dir=".",
        adapter_base_model_id=None,
    )
    model.buffer = {"first_label_token_mapping": {"nei": "nei", "ja": "ja"}}

    prompt = "S: x\nR: "
    fake_raw_map = {
        "S: x\nR:": SimpleNamespace(
            prompt_token_ids=[1, 2],
            prompt_logprobs=[None, {2: SimpleNamespace(logprob=-0.5)}],
        ),
        "S: x\nR: nei": SimpleNamespace(
            prompt_token_ids=[1, 2, 3],
            prompt_logprobs=[
                None,
                {2: SimpleNamespace(logprob=-0.5)},
                {3: SimpleNamespace(logprob=-1.8)},
            ],
        ),
        "S: x\nR: ja": SimpleNamespace(
            prompt_token_ids=[1, 2, 4],
            prompt_logprobs=[
                None,
                {2: SimpleNamespace(logprob=-0.5)},
                {4: SimpleNamespace(logprob=-0.2)},
            ],
        ),
    }

    def fake_run_vllm_core(inputs, prompt_key, sampling_params):
        assert sampling_params.prompt_logprobs == 1
        assert sampling_params.max_tokens == 1
        texts = inputs[prompt_key]
        return [""] * len(texts), [fake_raw_map[t] for t in texts]

    with (
        patch(
            "euroeval.benchmark_modules.vllm.SamplingParams",
            side_effect=lambda **kw: SimpleNamespace(**kw),
            create=True,
        ),
        patch.object(model, "_run_vllm_core", side_effect=fake_run_vllm_core),
    ):
        output = model.generate({"text": [prompt]})

    assert output.sequences == ["ja"]
    assert output.scores is not None
    assert output.scores[0][0] == [("ja", pytest.approx(-0.2)), ("nei", pytest.approx(-1.8))]


def test_multiple_choice_candidate_loglikelihood_extracts_prompt_choices(
    benchmark_config: BenchmarkConfig,
) -> None:
    """MCQ tasks extract only the prompt's active options (a-d) for candidate scoring."""
    cll_config = dataclasses.replace(
        benchmark_config,
        use_candidate_loglikelihood=True,
        generative_type=GenerativeType.BASE,
    )
    ds_cfg = MagicMock(spec=DatasetConfig)
    ds_cfg.task = MagicMock(
        task_group=TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION, requires_logprobs=False
    )
    ds_cfg.id2label = {0: "a", 1: "b", 2: "c", 3: "d", 4: "e"}
    ds_cfg.prompt_label_mapping = {"a": "a", "b": "b", "c": "c", "d": "d", "e": "e"}
    ds_cfg.labels = ["a", "b", "c", "d", "e"]

    model = object.__new__(LiteLLMModel)
    model.model_config = ModelConfig(
        model_id="hosted_vllm/test-base",
        revision="main",
        param=None,
        task="text-generation",
        languages=[],
        merge=False,
        inference_backend=InferenceBackend.LITELLM,
        model_type=ModelType.GENERATIVE,
        fresh=False,
        model_cache_dir=".",
        adapter_base_model_id=None,
    )
    model.dataset_config = ds_cfg
    model.benchmark_config = cll_config
    model.log_metadata = False
    model.generation_kwargs = {}
    model.log_metadata = False
    model.buffer = {"max_concurrent_calls": 4}
    model._parameter_adjustments = set()
    model._max_thinking_budget = None

    prompt = "Spurningur: Test?\nValmøguleikar:\na. ein\nb. tveir\nc. tríggir\nSvar: "
    scores_by_letter = {"a": -2.1, "b": -0.3, "c": -1.4}
    seen_texts: list[str] = []

    async def fake_generate_async(model_id, inputs, max_concurrent_calls, **kwargs):
        seen_texts.extend(inputs)
        successes = []
        for idx, text in enumerate(inputs):
            if text.endswith(":"):
                resp = _make_echo_response(
                    text=text, tokens=["P", ":"], token_logprobs=[None, -0.5]
                )
            else:
                letter = text[-1]
                resp = _make_echo_response(
                    text=text,
                    tokens=["P", ":", f" {letter}"],
                    token_logprobs=[None, -0.5, scores_by_letter[letter]],
                )
            successes.append((idx, resp))
        return successes, []

    with patch.object(model, "_generate_async", side_effect=fake_generate_async):
        output = model.generate({"text": [prompt]})

    # Only prefix + a, b, c should be scored (not d or e)
    assert len(seen_texts) == 4
    assert output.sequences == ["b"]
    extracted = extract_labels_from_generation(
        input_batch={"prompt": [prompt]},
        model_output=output,
        dataset_config=ds_cfg,
        model_config=model.model_config,
        first_label_token_mapping=model.buffer["first_label_token_mapping"],
    )
    assert list(extracted) == ["b"]


def test_non_classification_task_ignores_candidate_loglikelihood(
    benchmark_config: BenchmarkConfig,
) -> None:
    """When use_candidate_loglikelihood=True on QA, LiteLLMModel uses normal generation."""
    cll_config = dataclasses.replace(
        benchmark_config,
        use_candidate_loglikelihood=True,
        generative_type=GenerativeType.BASE,
    )
    ds_cfg = MagicMock(spec=DatasetConfig)
    ds_cfg.task = MagicMock(task_group=TaskGroup.QUESTION_ANSWERING, requires_logprobs=False)
    ds_cfg.labels = []

    model = object.__new__(LiteLLMModel)
    model.model_config = ModelConfig(
        model_id="hosted_vllm/test-base",
        revision="main",
        param=None,
        task="text-generation",
        languages=[],
        merge=False,
        inference_backend=InferenceBackend.LITELLM,
        model_type=ModelType.GENERATIVE,
        fresh=False,
        model_cache_dir=".",
        adapter_base_model_id=None,
    )
    model.dataset_config = ds_cfg
    model.benchmark_config = cll_config
    model.log_metadata = False
    model.generation_kwargs = {"max_tokens": 16}
    model.log_metadata = False
    model.buffer = {"max_concurrent_calls": 4}
    model._parameter_adjustments = set()
    model._max_thinking_budget = None

    async def fake_generate_async(model_id, inputs, max_concurrent_calls, **kwargs):
        assert "echo" not in kwargs
        resp = TextCompletionResponse(
            id="cmpl-qa",
            choices=[TextChoices(finish_reason="stop", index=0, text="Tórshavn")],
            model=model_id,
        )
        return [(0, resp)], []

    with (
        patch.object(
            model,
            "_generate_candidate_loglikelihoods",
            side_effect=AssertionError("should not be called for QA"),
        ),
        patch.object(model, "_generate_async", side_effect=fake_generate_async),
    ):
        output = model.generate({"text": ["Spurningur: Høvuðsstaður?\nSvar: "]})

    assert output.sequences == ["Tórshavn"]


def test_prepare_dataset_omits_json_wrapper_for_candidate_loglikelihood(
    benchmark_config: BenchmarkConfig,
) -> None:
    """Candidate log-likelihood disables JSON label wrapping in prepare_dataset."""
    cll_config = dataclasses.replace(
        benchmark_config,
        use_candidate_loglikelihood=True,
        generative_type=GenerativeType.BASE,
    )
    ds_cfg = MagicMock(spec=DatasetConfig)
    ds_cfg.task = MagicMock(task_group=TaskGroup.SEQUENCE_CLASSIFICATION)

    model = object.__new__(LiteLLMModel)
    model.model_config = ModelConfig(
        model_id="hosted_vllm/test-base",
        revision="main",
        param=None,
        task="text-generation",
        languages=[],
        merge=False,
        inference_backend=InferenceBackend.LITELLM,
        model_type=ModelType.GENERATIVE,
        fresh=False,
        model_cache_dir=".",
        adapter_base_model_id=None,
    )
    model.dataset_config = ds_cfg
    model.benchmark_config = cll_config
    model.log_metadata = False

    with patch("euroeval.benchmark_modules.litellm._prepare_dataset_helper") as helper:
        model.prepare_dataset(dataset=MagicMock(), task=ds_cfg.task, itr_idx=0)
        assert helper.call_args.kwargs["classification_output_key"] is None

    model.benchmark_config = dataclasses.replace(
        cll_config, use_candidate_loglikelihood=False
    )
    with patch("euroeval.benchmark_modules.litellm._prepare_dataset_helper") as helper:
        model.prepare_dataset(dataset=MagicMock(), task=ds_cfg.task, itr_idx=0)
        assert helper.call_args.kwargs["classification_output_key"] == "label"

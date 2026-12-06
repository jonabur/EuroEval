"""Tests for the `task_group_utils.token_classification` module."""

import json

from euroeval.data_models import DatasetConfig, GenerativeModelOutput
from euroeval.languages import FAROESE
from euroeval.prompt_templates.named_entity_recognition import NER_TEMPLATES
from euroeval.task_group_utils.token_classification import (
    extract_labels_from_generation,
    serialise_ner_tags,
    serialised_ner_content_length,
)
from euroeval.tasks import NER


class TestSerialiseNerTags:
    """Tests for `serialise_ner_tags`."""

    prompt_label_mapping = {
        "b-per": "person",
        "i-per": "person",
        "b-loc": "place",
        "i-loc": "place",
        "o": "ingen",
    }

    def test_includes_all_labels_even_when_empty(self) -> None:
        """Every prompt label appears, with an empty list when no entity is tagged."""
        result = serialise_ner_tags(
            tokens=["hello", "world"],
            labels=["o", "o"],
            prompt_label_mapping=self.prompt_label_mapping,
        )
        assert json.loads(result) == {"person": [], "place": [], "ingen": []}

    def test_serialises_entities_as_json(self) -> None:
        """Tagged tokens are grouped by localised label into a JSON object string."""
        tokens = ["John", "Doe", "visited", "New", "York"]
        labels = ["b-per", "i-per", "o", "b-loc", "i-loc"]
        result = serialise_ner_tags(
            tokens=tokens, labels=labels, prompt_label_mapping=self.prompt_label_mapping
        )
        assert json.loads(result) == {
            "person": ["John Doe"],
            "place": ["New York"],
            "ingen": [],
        }

    def test_unknown_tag_is_ignored(self) -> None:
        """Tags absent from the mapping are skipped rather than raising."""
        result = serialise_ner_tags(
            tokens=["foo", "bar"],
            labels=["b-misc", "o"],
            prompt_label_mapping=self.prompt_label_mapping,
        )
        assert json.loads(result) == {"person": [], "place": [], "ingen": []}


class TestSerialisedNerContentLength:
    """Tests for `serialised_ner_content_length`."""

    prompt_label_mapping = {
        "b-per": "person",
        "i-per": "person",
        "b-loc": "place",
        "o": "ingen",
    }

    def test_counts_only_entity_characters(self) -> None:
        """The length sums the entity strings, excluding the JSON scaffolding."""
        serialised = serialise_ner_tags(
            tokens=["John", "Doe", "visited", "Paris"],
            labels=["b-per", "i-per", "o", "b-loc"],
            prompt_label_mapping=self.prompt_label_mapping,
        )
        # "John Doe" (8) + "Paris" (5) = 13, regardless of the much longer JSON string.
        assert serialised_ner_content_length(serialised) == 13
        assert len(serialised) > 13

    def test_zero_when_no_entities(self) -> None:
        """An answer with no tagged entities has zero content characters."""
        serialised = serialise_ner_tags(
            tokens=["hello", "world"],
            labels=["o", "o"],
            prompt_label_mapping=self.prompt_label_mapping,
        )
        assert serialised_ner_content_length(serialised) == 0


class TestExtractLabelsFromGeneration:
    """Tests for contiguous token-span alignment in `extract_labels_from_generation`."""

    dataset_config = DatasetConfig(
        name="synthetic-ner-fo",
        task=NER,
        languages=[FAROESE],
        labels=["o", "b-per", "i-per", "b-org", "i-org"],
        prompt_label_mapping={
            "b-per": "person",
            "i-per": "person",
            "b-org": "org",
            "i-org": "org",
        },
    )

    def test_does_not_match_substrings_of_longer_tokens(self) -> None:
        """Entity 'Ann' must not tag 'Annabelle'."""
        tokens = ["Ann", "met", "Annabelle"]
        out = GenerativeModelOutput(sequences=[json.dumps({"person": ["Ann"]})])
        preds = extract_labels_from_generation(
            input_batch={"tokens": [tokens]},
            model_output=out,
            dataset_config=self.dataset_config,
        )
        assert preds == [["b-per", "o", "o"]]

    def test_requires_contiguous_multiword_span(self) -> None:
        """Entity 'North Bank' must not tag an earlier isolated 'North'."""
        tokens = ["North", "of", "the", "North", "Bank"]
        out = GenerativeModelOutput(sequences=[json.dumps({"org": ["North Bank"]})])
        preds = extract_labels_from_generation(
            input_batch={"tokens": [tokens]},
            model_output=out,
            dataset_config=self.dataset_config,
        )
        assert preds == [["o", "o", "o", "b-org", "i-org"]]

    def test_matches_single_and_repeated_occurrences_sequentially(self) -> None:
        """One listed mention tags one occurrence; two mentions tag both."""
        tokens = ["Ann", "greeted", "Ann"]
        one = extract_labels_from_generation(
            input_batch={"tokens": [tokens]},
            model_output=GenerativeModelOutput(
                sequences=[json.dumps({"person": ["Ann"]})]
            ),
            dataset_config=self.dataset_config,
        )
        two = extract_labels_from_generation(
            input_batch={"tokens": [tokens]},
            model_output=GenerativeModelOutput(
                sequences=[json.dumps({"person": ["Ann", "Ann"]})]
            ),
            dataset_config=self.dataset_config,
        )
        assert one == [["b-per", "o", "o"]]
        assert two == [["b-per", "o", "b-per"]]

    def test_roundtrip_adjacent_same_type_entities(self) -> None:
        """Serialising and re-parsing adjacent entities preserves BIO boundaries."""
        tokens = ["Ann", "Bob", "visited", "North", "Bank"]
        gold = ["b-per", "b-per", "o", "b-org", "i-org"]
        serialised = serialise_ner_tags(
            tokens=tokens,
            labels=gold,
            prompt_label_mapping=self.dataset_config.prompt_label_mapping,
        )
        preds = extract_labels_from_generation(
            input_batch={"tokens": [tokens]},
            model_output=GenerativeModelOutput(sequences=[serialised]),
            dataset_config=self.dataset_config,
        )
        assert preds == [gold]


def test_faroese_ner_instruction_prompt_is_faroese_not_icelandic() -> None:
    """Faroese NER instruction prompt must not contain Icelandic text or letters."""
    prompt = NER_TEMPLATES[FAROESE].default_instruction_prompt
    assert "þ" not in prompt.lower()
    assert "ö" not in prompt.lower()
    assert "Greindu" not in prompt
    assert "setningunni" not in prompt
    assert "{text}" in prompt
    assert "{labels_str}" in prompt

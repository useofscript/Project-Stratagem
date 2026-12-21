import json

import pytest

from stratagem_model.contamination import normalize_words
from stratagem_model.dataset_prep import prepare_sft_dataset
from stratagem_model.near_duplicates import NearDuplicateIndex, jaccard, shingles

ANSWER = (
    "To restart the network service on most Linux systems, run systemctl restart "
    "NetworkManager, then check the status with systemctl status NetworkManager and "
    "read the journal for errors if the interface does not come back up"
)


def _items(text):
    return shingles(normalize_words(text))


def test_shingles_and_jaccard():
    assert jaccard(_items(ANSWER), _items(ANSWER.upper())) == 1.0
    assert jaccard(_items("one two"), _items("three four")) == 0.0
    assert len(_items("too short")) == 1
    assert shingles([]) == frozenset()


def test_index_finds_small_edits_and_ignores_different_text():
    index = NearDuplicateIndex(threshold=0.7)
    index.add(_items(ANSWER))
    index.add(_items("Bake the bread at two hundred degrees for forty minutes until golden brown on top"))
    edited = ANSWER.replace("errors", "warnings")
    match = index.find(_items(edited))
    assert match is not None and match[0] == 0 and 0.7 <= match[1] < 1.0
    assert index.find(_items("Completely unrelated text about sailing boats across a calm blue sea")) is None


def test_index_is_reproducible():
    first, second = NearDuplicateIndex(seed=3), NearDuplicateIndex(seed=3)
    assert first._signature(_items(ANSWER)) == second._signature(_items(ANSWER))


@pytest.mark.parametrize("threshold", [0.0, 1.5])
def test_index_rejects_bad_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        NearDuplicateIndex(threshold=threshold)


def _record(user, answer):
    return {
        "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
        "metadata": {"source": "owned-test-data", "license": "user-owned"},
    }


def test_prepare_sft_dataset_drops_near_duplicates_only_when_asked(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text("\n".join(json.dumps(item) for item in [
        _record("How do I restart networking?", ANSWER),
        _record("How do I restart networking?", ANSWER.replace("errors", "warnings")),
        _record("How long should bread bake?", "About forty minutes at two hundred degrees."),
    ]) + "\n", encoding="utf-8")

    default = prepare_sft_dataset([source], tmp_path / "default", validation_fraction=0.0)
    assert default["unique_records"] == 3
    assert default["near_duplicates_removed"] == 0 and default["near_duplicate_threshold"] is None

    manifest = prepare_sft_dataset(
        [source], tmp_path / "dedup", validation_fraction=0.0, near_duplicate_threshold=0.7
    )
    assert manifest["unique_records"] == 2
    assert manifest["near_duplicates_removed"] == 1
    pair = manifest["near_duplicates"][0]
    assert pair["removed"].endswith("source.jsonl:2") and pair["kept"].endswith("source.jsonl:1")
    assert 0.7 <= pair["similarity"] < 1.0
    written = (tmp_path / "dedup" / "train.jsonl").read_text(encoding="utf-8")
    assert "warnings" not in written and "errors" in written

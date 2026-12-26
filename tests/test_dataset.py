"""Tests for cocapn_training.dataset."""

import json
import os
import tempfile

import pytest

from cocapn_training.dataset import Dataset


def tile(tile_id, domain="math", confidence=0.5):
    return {"id": tile_id, "domain": domain, "confidence": confidence, "q": "q%s" % tile_id}


def test_empty_dataset():
    ds = Dataset()
    assert ds.size == 0
    assert len(ds) == 0
    assert ds.to_list() == []


def test_jsonl_round_trip():
    tiles = [tile("1"), tile("2")]
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "tiles.jsonl")
        Dataset(tiles).save_jsonl(path)
        restored = Dataset.load_jsonl(path)
    assert restored.size == 2
    assert restored.to_list() == tiles


def test_load_jsonl_skips_blank_lines():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "tiles.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": "1"}) + "\n")
            fh.write("\n")
            fh.write(json.dumps({"id": "2"}) + "\n")
        ds = Dataset.load_jsonl(path)
    assert ds.size == 2


def test_save_jsonl_writes_one_json_object_per_line():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "tiles.jsonl")
        Dataset([{"id": "1"}, {"id": "2"}]).save_jsonl(path)
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    assert len(lines) == 2
    assert [json.loads(line) for line in lines] == [{"id": "1"}, {"id": "2"}]


def test_filter_returns_matching_tiles_only():
    ds = Dataset([tile("1", domain="math"), tile("2", domain="coding")])
    filtered = ds.filter(lambda t: t["domain"] == "coding")
    assert filtered.size == 1
    assert filtered[0]["id"] == "2"


def test_filter_does_not_mutate_the_source():
    ds = Dataset([tile("1"), tile("2")])
    ds.filter(lambda t: False)
    assert ds.size == 2


def test_shuffle_is_deterministic_for_a_seed():
    tiles = [tile(str(i)) for i in range(20)]
    a = Dataset(tiles).shuffle(seed=7).to_list()
    b = Dataset(tiles).shuffle(seed=7).to_list()
    assert a == b
    assert sorted(a, key=lambda t: t["id"]) == sorted(tiles, key=lambda t: t["id"])


def test_shuffle_keeps_every_tile():
    tiles = [tile(str(i)) for i in range(20)]
    shuffled = Dataset(tiles).shuffle(seed=1)
    assert shuffled.size == len(tiles)


def test_split_partitions_every_tile_exactly_once():
    tiles = [tile(str(i)) for i in range(10)]
    train, val, test = Dataset(tiles).split(train=0.8, val=0.1, test=0.1, seed=42)
    assert train.size == 8
    assert val.size == 1
    assert test.size == 1
    ids = [t["id"] for t in train] + [t["id"] for t in val] + [t["id"] for t in test]
    assert sorted(ids) == sorted(t["id"] for t in tiles)


def test_split_normalises_unnormalised_ratios():
    tiles = [tile(str(i)) for i in range(10)]
    train, val, test = Dataset(tiles).split(train=8, val=1, test=1, seed=1)
    assert (train.size, val.size, test.size) == (8, 1, 1)


def test_split_with_zero_ratios_raises():
    with pytest.raises(ValueError):
        Dataset([tile("1")]).split(train=0, val=0, test=0)


def test_split_of_empty_dataset_is_empty():
    train, val, test = Dataset().split()
    assert train.size == val.size == test.size == 0


def test_domains_are_sorted_and_unique():
    ds = Dataset([tile("1", domain="math"), tile("2", domain="coding"), tile("3", domain="math")])
    assert ds.domains == ["coding", "math"]


def test_confidence_distribution_counts_scores():
    ds = Dataset([
        {"confidence": 0.5},
        {"confidence": 0.5},
        {"confidence": 0.25},
        {"no_confidence": True},
    ])
    assert ds.confidence_distribution == {0.5: 2, 0.25: 1}


def test_sequence_interface():
    ds = Dataset([tile("1"), tile("2")])
    assert len(ds) == 2
    assert [t["id"] for t in ds] == ["1", "2"]
    assert ds[1]["id"] == "2"


def test_to_list_returns_a_copy():
    ds = Dataset([tile("1")])
    copy = ds.to_list()
    copy.append(tile("2"))
    assert ds.size == 1

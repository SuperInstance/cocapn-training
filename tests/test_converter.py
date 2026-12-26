"""Tests for cocapn_training.converter."""

import json
import os
import tempfile

from cocapn_training.converter import hf_to_jsonl, jsonl_to_hf, tiles_to_jsonl


def tile(tile_id, domain="math"):
    return {"id": tile_id, "domain": domain, "question": "q%s" % tile_id, "answer": "a%s" % tile_id}


def test_jsonl_to_hf_writes_the_three_splits_and_a_card():
    tiles = [tile(str(i)) for i in range(10)]
    with tempfile.TemporaryDirectory() as tmpdir:
        source = os.path.join(tmpdir, "in.jsonl")
        out_dir = os.path.join(tmpdir, "hf")
        with open(source, "w", encoding="utf-8") as fh:
            for t in tiles:
                fh.write(json.dumps(t) + "\n")

        jsonl_to_hf(source, out_dir)

        assert sorted(os.listdir(out_dir)) == [
            "dataset_card.md",
            "test.jsonl",
            "train.jsonl",
            "val.jsonl",
        ]
        card = open(os.path.join(out_dir, "dataset_card.md"), encoding="utf-8").read()
        assert "# Dataset Card" in card
        assert "math" in card

        train = [json.loads(l) for l in open(os.path.join(out_dir, "train.jsonl"), encoding="utf-8")]
        val = [json.loads(l) for l in open(os.path.join(out_dir, "val.jsonl"), encoding="utf-8")]
        test = [json.loads(l) for l in open(os.path.join(out_dir, "test.jsonl"), encoding="utf-8")]
        assert len(train) == 8
        assert len(val) == 1
        assert len(test) == 1


def test_hf_to_jsonl_recombines_the_splits():
    tiles = [tile(str(i)) for i in range(10)]
    with tempfile.TemporaryDirectory() as tmpdir:
        source = os.path.join(tmpdir, "in.jsonl")
        hf_dir = os.path.join(tmpdir, "hf")
        out = os.path.join(tmpdir, "out.jsonl")
        with open(source, "w", encoding="utf-8") as fh:
            for t in tiles:
                fh.write(json.dumps(t) + "\n")

        jsonl_to_hf(source, hf_dir)
        hf_to_jsonl(hf_dir, out)

        restored = [json.loads(l) for l in open(out, encoding="utf-8")]
        assert len(restored) == 10
        assert sorted(t["id"] for t in restored) == sorted(t["id"] for t in tiles)


def test_hf_to_jsonl_ignores_missing_splits():
    with tempfile.TemporaryDirectory() as tmpdir:
        hf_dir = os.path.join(tmpdir, "hf")
        os.makedirs(hf_dir)
        out = os.path.join(tmpdir, "out.jsonl")
        hf_to_jsonl(hf_dir, out)
        assert open(out, encoding="utf-8").read() == ""


def test_tiles_to_jsonl_writes_the_tiles():
    with tempfile.TemporaryDirectory() as tmpdir:
        out = os.path.join(tmpdir, "out.jsonl")
        tiles_to_jsonl([tile("1"), tile("2")], out)
        restored = [json.loads(l) for l in open(out, encoding="utf-8")]
        assert [t["id"] for t in restored] == ["1", "2"]

"""Tests for cocapn_training.quality."""

import pytest

from cocapn_training.dataset import Dataset
from cocapn_training.quality import DatasetReport, score_dataset, score_tile


def good_tile(**overrides):
    tile = {
        "question": "q" * 60,
        "answer": "a" * 165,
        "confidence": 1.0,
        "domain": "math",
    }
    tile.update(overrides)
    return tile


def test_score_is_within_unit_range():
    assert 0.0 <= score_tile(good_tile()) <= 1.0


def test_perfect_tile_scores_one():
    assert score_tile(good_tile()) == 1.0


def test_empty_tile_scores_low():
    assert score_tile({}) < 0.4


def test_lower_confidence_lowers_the_score():
    assert score_tile(good_tile(confidence=0.1)) < score_tile(good_tile(confidence=0.9))


def test_domain_mismatch_is_penalised():
    matched = score_tile(good_tile(), target_domain="math")
    mismatched = score_tile(good_tile(), target_domain="coding")
    assert mismatched < matched


def test_score_is_rounded_to_four_decimals():
    score = score_tile(good_tile(confidence=0.333333))
    assert score == round(score, 4)


def test_score_dataset_requires_a_dataset():
    with pytest.raises(TypeError):
        score_dataset([{"question": "q"}])


def test_score_dataset_of_empty_dataset():
    report = score_dataset(Dataset())
    assert isinstance(report, DatasetReport)
    assert report.min_quality == 0.0
    assert report.max_quality == 0.0
    assert report.mean_quality == 0.0
    assert report.median_quality == 0.0
    assert report.low_quality_count == 0
    assert report.domain_coverage == 0.0


def test_score_dataset_reports_aggregate_metrics():
    dataset = Dataset([good_tile(), good_tile(confidence=0.2), good_tile(domain="coding"), {}])
    report = score_dataset(dataset)
    assert report.min_quality <= report.mean_quality <= report.max_quality
    # Only the empty tile falls below the 0.4 low-quality threshold.
    assert report.low_quality_count == 1
    assert report.domain_coverage == pytest.approx(2 / 8)


def test_domain_coverage_counts_only_known_domains():
    dataset = Dataset([good_tile(domain="math"), good_tile(domain="not-a-domain")])
    assert score_dataset(dataset).domain_coverage == pytest.approx(1 / 8)

"""Tests for cocapn_training.augment."""

from cocapn_training.augment import combine_tiles, paraphrase_question, vary_confidence


def tile(question="What is 2+2?", answer="4", confidence=0.5, domain="math"):
    return {"question": question, "answer": answer, "confidence": confidence, "domain": domain}


def test_paraphrase_returns_the_requested_number_of_tiles():
    results = paraphrase_question(tile(), n=3, seed=1)
    assert len(results) == 3


def test_paraphrase_does_not_mutate_the_original():
    original = tile()
    paraphrase_question(original, n=3, seed=1)
    assert original["question"] == "What is 2+2?"


def test_paraphrase_rewrites_the_question_but_keeps_the_rest():
    original = tile()
    result = paraphrase_question(original, n=1, seed=1)[0]
    assert result["question"] != original["question"]
    assert "What is 2+2?" in result["question"]
    assert result["answer"] == original["answer"]
    assert result["domain"] == original["domain"]


def test_paraphrase_is_deterministic_for_a_seed():
    a = paraphrase_question(tile(), n=3, seed=42)
    b = paraphrase_question(tile(), n=3, seed=42)
    assert [t["question"] for t in a] == [t["question"] for t in b]


def test_paraphrase_cannot_exceed_the_template_pool():
    assert len(paraphrase_question(tile(), n=100, seed=1)) == 8


def test_paraphrase_with_zero_returns_nothing():
    assert paraphrase_question(tile(), n=0, seed=1) == []


def test_vary_confidence_stays_in_range():
    for seed in range(20):
        result = vary_confidence(tile(confidence=0.5), sigma=1.0, seed=seed)
        assert 0.0 <= result["confidence"] <= 1.0


def test_vary_confidence_clamps_low_values():
    result = vary_confidence(tile(confidence=0.0), sigma=5.0, seed=3)
    assert result["confidence"] >= 0.0


def test_vary_confidence_does_not_mutate_the_original():
    original = tile(confidence=0.5)
    vary_confidence(original, sigma=0.5, seed=1)
    assert original["confidence"] == 0.5


def test_vary_confidence_is_deterministic_for_a_seed():
    a = vary_confidence(tile(), sigma=0.2, seed=11)
    b = vary_confnowledge = vary_confidence(tile(), sigma=0.2, seed=11)
    assert a["confidence"] == b["confidence"]


def test_combine_tiles_merges_answers_and_averages_confidence():
    combined = combine_tiles(
        tile(question="Q1", answer="A1", confidence=0.4, domain="math"),
        tile(question="Q2", answer="A2", confidence=0.8, domain="coding"),
    )
    assert combined["question"] == "Q1"
    assert combined["answer"] == "A1 A2"
    assert combined["confidence"] == 0.6
    assert combined["domain"] == "math"

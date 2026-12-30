import pytest

from app.analysis.verified_shot_statistics import summarize_verified_shots


def verified(outcome, number, start=10, end=20):
    return {
        "shot_number": number,
        "outcome": outcome,
        "verification": {
            "status": "verified",
            "source": "human_review",
            "reviewer": "reviewer-1",
            "evidence_start_frame": start,
            "evidence_end_frame": end,
        },
    }


def test_empty_session():
    result = summarize_verified_shots([])
    assert result["shot_attempts"] == 0
    assert result["shooting_percentage"] is None


def test_all_unknown():
    result = summarize_verified_shots([
        {"shot_number": 1},
        {"shot_number": 2, "outcome": "unknown"},
    ])
    assert result["unknown"] == 2
    assert result["made"] == 0
    assert result["missed"] == 0
    assert result["shooting_percentage"] is None


def test_verified_mixed_session():
    shots = [
        verified("made", i) for i in range(1, 6)
    ] + [
        verified("missed", i) for i in range(6, 9)
    ] + [
        {"shot_number": 9},
        {"shot_number": 10},
    ]
    result = summarize_verified_shots(shots)
    assert result["shot_attempts"] == 10
    assert result["made"] == 5
    assert result["missed"] == 3
    assert result["unknown"] == 2
    assert result["classified_attempts"] == 8
    assert result["shooting_percentage"] == 62.5
    assert result["all_attempts_classified"] is False


@pytest.mark.parametrize("outcome", ["made", "missed"])
def test_unverified_outcome_rejected(outcome):
    with pytest.raises(ValueError):
        summarize_verified_shots([{
            "shot_number": 1,
            "outcome": outcome,
        }])


def test_detector_claim_cannot_verify_outcome():
    shot = verified("made", 1)
    shot["verification"]["source"] = "ball_detector"
    with pytest.raises(ValueError):
        summarize_verified_shots([shot])


def test_missing_reviewer_rejected():
    shot = verified("missed", 1)
    shot["verification"]["reviewer"] = ""
    with pytest.raises(ValueError):
        summarize_verified_shots([shot])


def test_invalid_evidence_window_rejected():
    shot = verified("made", 1, start=20, end=10)
    with pytest.raises(ValueError):
        summarize_verified_shots([shot])


def test_duplicate_shot_numbers_rejected():
    with pytest.raises(ValueError):
        summarize_verified_shots([
            {"shot_number": 1},
            {"shot_number": 1},
        ])


def test_invalid_outcome_rejected():
    with pytest.raises(ValueError):
        summarize_verified_shots([{
            "shot_number": 1,
            "outcome": "probably_made",
        }])


def test_complete_verified_session():
    result = summarize_verified_shots([
        verified("made", 1),
        verified("missed", 2),
    ])
    assert result["shooting_percentage"] == 50.0
    assert result["all_attempts_classified"] is True
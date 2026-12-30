"""Phase 44: malformed nested evidence statuses must fail closed."""

import pytest

from app.analysis.shot_evidence_quality import summarize_shot_evidence


@pytest.mark.parametrize(
    "malformed_status",
    [
        [],
        {},
        ["observed"],
    ],
)
def test_unhashable_evidence_status_is_insufficient(malformed_status):
    shot = {
        "shot_outcome": "unknown",
        "trajectory_2d": {
            "status": malformed_status,
        },
    }

    result = summarize_shot_evidence(shot)

    assert result["status"] == "insufficient_evidence"
    assert result["observed_count"] == 0
    assert result["unavailable_count"] == 1
    assert result["total_count"] == 1
    assert result["sources"]["trajectory_2d"] == "insufficient_evidence"
    assert shot["shot_outcome"] == "unknown"


def test_unknown_string_status_is_insufficient():
    result = summarize_shot_evidence(
        {"trajectory_2d": {"status": "unrecognized"}}
    )

    assert result["observed_count"] == 0
    assert result["sources"]["trajectory_2d"] == "insufficient_evidence"


def test_valid_observed_status_remains_observed():
    result = summarize_shot_evidence(
        {"trajectory_2d": {"status": "observed_descriptive_only"}}
    )

    assert result["status"] == "all_sources_observed"
    assert result["observed_count"] == 1
    assert result["total_count"] == 1
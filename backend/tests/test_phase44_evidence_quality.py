"""Phase 44: descriptive evidence quality, never technique confidence."""

import pytest


def summarize(shot):
    from app.analysis.shot_evidence_quality import summarize_shot_evidence
    return summarize_shot_evidence(shot)


def sample_shot():
    return {
        "shot_number": 1,
        "shot_outcome": "unknown",
        "mechanics": {
            "metrics": {
                "elbow_angle_release": {
                    "state": "observed",
                    "value": 85.0,
                    "evidence_frames": [12],
                },
                "landing_balance": {
                    "state": "not_assessed",
                    "value": None,
                    "evidence_frames": [],
                },
            },
        },
        "trajectory_2d": {"status": "insufficient_evidence"},
        "follow_through_2d": {"status": "observed_descriptive_only"},
        "support_thumb_evidence": {"status": "insufficient_evidence"},
        "shooting_finger_evidence": {"status": "insufficient_evidence"},
        "support_arm_evidence": {"status": "observed_descriptive_only"},
        "support_hand_ball_evidence": {"status": "insufficient_evidence"},
        "setup_to_release_body_2d": {"status": "observed_descriptive_only"},
        "release_to_end_body_2d": {"status": "insufficient_evidence"},
    }


def test_reports_exact_observed_and_unavailable_counts():
    result = summarize(sample_shot())
    assert result["status"] == "partial_evidence"
    assert result["observed_count"] == 4
    assert result["unavailable_count"] == 6
    assert result["total_count"] == 10


def test_identifies_each_evidence_source():
    result = summarize(sample_shot())
    assert set(result["sources"]) == {
        "elbow_angle_release",
        "landing_balance",
        "trajectory_2d",
        "follow_through_2d",
        "support_thumb_evidence",
        "shooting_finger_evidence",
        "support_arm_evidence",
        "support_hand_ball_evidence",
        "setup_to_release_body_2d",
        "release_to_end_body_2d",
    }
    assert result["sources"]["elbow_angle_release"] == "observed"
    assert result["sources"]["landing_balance"] == "not_assessed"
    assert result["sources"]["follow_through_2d"] == "observed_descriptive_only"


def test_no_observations_means_insufficient_evidence():
    shot = sample_shot()
    shot["mechanics"]["metrics"]["elbow_angle_release"]["state"] = (
        "insufficient_evidence"
    )
    shot["follow_through_2d"]["status"] = "insufficient_evidence"
    shot["support_arm_evidence"]["status"] = "insufficient_evidence"
    shot["setup_to_release_body_2d"]["status"] = "insufficient_evidence"

    result = summarize(shot)
    assert result["status"] == "insufficient_evidence"
    assert result["observed_count"] == 0


def test_all_observed_means_complete_observation_coverage():
    shot = sample_shot()
    for metric in shot["mechanics"]["metrics"].values():
        metric["state"] = "observed"
        metric["evidence_frames"] = [12]
        metric["value"] = 85.0

    for key, value in shot.items():
        if isinstance(value, dict) and key != "mechanics":
            value["status"] = "observed_descriptive_only"

    result = summarize(shot)
    assert result["status"] == "all_sources_observed"
    assert result["observed_count"] == result["total_count"]


def test_missing_sources_do_not_become_observed():
    result = summarize({"shot_number": 1, "shot_outcome": "unknown"})
    assert result["observed_count"] == 0
    assert result["status"] == "insufficient_evidence"


def test_unknown_outcome_is_preserved():
    shot = sample_shot()
    before = shot["shot_outcome"]
    result = summarize(shot)

    assert shot["shot_outcome"] == before == "unknown"
    assert "shot_outcome" not in result


def test_no_numeric_technique_or_outcome_confidence():
    result = summarize(sample_shot())
    assert "confidence" not in result
    assert "confidence_percent" not in result
    assert "technique_score" not in result
    assert "outcome_probability" not in result
    assert "made" not in str(result).lower()
    assert "missed" not in str(result).lower()


def test_does_not_mutate_input():
    import copy
    shot = sample_shot()
    original = copy.deepcopy(shot)
    summarize(shot)
    assert shot == original


@pytest.mark.parametrize("bad", [None, [], "shot", 4])
def test_rejects_non_dictionary_shot(bad):
    with pytest.raises(ValueError):
        summarize(bad)


def test_rejects_unrecognized_status_instead_of_inventing_evidence():
    shot = sample_shot()
    shot["trajectory_2d"]["status"] = "definitely_perfect"
    result = summarize(shot)

    assert result["sources"]["trajectory_2d"] != "observed"
    assert result["observed_count"] == 4
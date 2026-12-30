from copy import deepcopy

import pytest

from app.coaching.coach_reference_comparison import (
    compare_coach_reference,
)


def metrics(elbow=90.0):
    return {
        "shots": [{
            "shot_number": 1,
            "arm": "right",
            "release_frame": 10,
            "set": {
                "elbow_angle": elbow - 10,
                "hip_angle": 130.0,
                "knee_angle": 120.0,
            },
            "release": {
                "elbow_angle": elbow,
                "hip_angle": 150.0,
                "knee_angle": 160.0,
                "ball_velocity_pixels_per_second": 200.0,
                "ball_velocity_meters_per_second": None,
            },
            "follow_through": {
                "elbow_angle": elbow + 20,
            },
        }],
    }


def compare(player=None, reference=None, number=1):
    return compare_coach_reference(
        player if player is not None else metrics(80),
        reference if reference is not None else metrics(90),
        number,
        reference_approved=True,
    )


def test_measured_angle_difference():
    result = compare()
    angle = result["shots"][0]["phases"]["release"][
        "elbow_angle"
    ]

    assert angle["player_degrees"] == 80.0
    assert angle["reference_degrees"] == 90.0
    assert angle["difference_degrees"] == -10.0
    assert angle["comparable"] is True


def test_read_only():
    player = metrics(80)
    reference = metrics(90)
    before_player = deepcopy(player)
    before_reference = deepcopy(reference)

    compare(player, reference)

    assert player == before_player
    assert reference == before_reference


def test_unknown_outcomes():
    result = compare()

    assert result["made_count"] is None
    assert result["missed_count"] is None
    assert result["unconfirmed_count"] == 1
    assert result["shots"][0]["outcome"] == "unknown"


def test_missing_measurement_not_invented():
    player = metrics()
    player["shots"][0]["release"]["elbow_angle"] = None

    angle = compare(player=player)["shots"][0][
        "phases"
    ]["release"]["elbow_angle"]

    assert angle["difference_degrees"] is None
    assert angle["comparable"] is False


def test_missing_reference_measurement():
    reference = metrics()
    reference["shots"][0]["release"].pop("elbow_angle")

    angle = compare(reference=reference)["shots"][0][
        "phases"
    ]["release"]["elbow_angle"]

    assert angle["difference_degrees"] is None


def test_speed_units_preserved():
    result = compare()
    speed = result["shots"][0]["release_ball_speed"]

    assert speed["pixels_per_second"] == 200.0
    assert speed["meters_per_second"] is None
    assert speed["physical_speed_requires_calibration"]


def test_approval_required():
    with pytest.raises(ValueError):
        compare_coach_reference(
            metrics(), metrics(), 1
        )


@pytest.mark.parametrize("number", [0, -1, True, 99])
def test_invalid_reference_number(number):
    with pytest.raises(ValueError):
        compare(number=number)


@pytest.mark.parametrize("value", [
    float("nan"),
    float("inf"),
    True,
    "90",
])
def test_invalid_angle_is_unavailable(value):
    player = metrics()
    player["shots"][0]["release"]["elbow_angle"] = value

    result = compare(player=player)
    angle = result["shots"][0]["phases"]["release"][
        "elbow_angle"
    ]

    assert angle["player_degrees"] is None
    assert angle["difference_degrees"] is None


def test_duplicate_shots_rejected():
    player = metrics()
    player["shots"].append(
        deepcopy(player["shots"][0])
    )

    with pytest.raises(ValueError):
        compare(player=player)


def test_missing_shots_rejected():
    with pytest.raises(ValueError):
        compare(player={})


def test_metrics_wrapper_supported():
    result = compare(
        player={"metrics": metrics(80)},
        reference={"metrics": metrics(90)},
    )

    assert result["player_shot_count"] == 1


def test_multiple_player_shots():
    player = metrics(80)
    second = deepcopy(player["shots"][0])
    second["shot_number"] = 2
    second["release"]["elbow_angle"] = 95.0
    player["shots"].append(second)

    result = compare(player=player)

    assert result["player_shot_count"] == 2
    assert result["unconfirmed_count"] == 2
    assert result["shots"][1]["phases"]["release"][
        "elbow_angle"
    ]["difference_degrees"] == 5.0

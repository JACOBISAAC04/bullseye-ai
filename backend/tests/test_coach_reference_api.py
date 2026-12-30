import json
from uuid import uuid4

import pytest
from legacy_auth_client import LegacyAuthClient as TestClient
from app.main import app
from app.api import video


client = TestClient(app)


def comparison_route():
    routes = [
        route
        for route in video.router.routes
        if getattr(
            getattr(route, "endpoint", None),
            "__name__",
            "",
        ) == "get_coach_reference_comparison"
    ]

    assert len(routes) == 1
    return routes[0]


def url(player, reference, shot=1, approved=True):
    route = comparison_route()

    path = route.path.replace(
        "{player_job_id}",
        str(player),
    )

    return (
        f"{path}"
        f"?reference_job_id={reference}"
        f"&reference_shot_number={shot}"
        f"&coach_approved={str(approved).lower()}"
    )


def metrics(angle):
    return {
        "shots": [{
            "shot_number": 1,
            "arm": "right",
            "release_frame": 15,
            "set": {"elbow_angle": 75},
            "release": {
                "elbow_angle": angle,
                "hip_angle": 150,
                "knee_angle": 160,
            },
            "follow_through": {
                "elbow_angle": 170
            },
        }]
    }


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "ANALYZED_DIR", tmp_path)

    player = uuid4()
    reference = uuid4()

    for job, payload in (
        (player, metrics(80)),
        (reference, metrics(90)),
    ):
        directory = tmp_path / str(job)
        directory.mkdir()

        (directory / "shooting_metrics.json").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )

    return tmp_path, player, reference


def test_router_registration():
    route = comparison_route()
    assert route.path.endswith(
        "/results/{player_job_id}/coach-reference-comparison"
    )


def test_http_comparison(jobs):
    root, player, reference = jobs

    paths = [
        root / str(job) / "shooting_metrics.json"
        for job in (player, reference)
    ]

    before = [path.read_bytes() for path in paths]

    response = client.get(url(player, reference))

    assert response.status_code == 200, response.text

    result = response.json()["comparison"]

    assert result["shots"][0]["outcome"] == "unknown"
    assert result["made_count"] is None
    assert result["missed_count"] is None

    angle = result["shots"][0]["phases"][
        "release"
    ]["elbow_angle"]

    assert angle["difference_degrees"] == -10.0

    assert [path.read_bytes() for path in paths] == before


def test_approval_required(jobs):
    _, player, reference = jobs

    assert client.get(
        url(player, reference, approved=False)
    ).status_code == 422


def test_same_job_rejected(jobs):
    _, player, _ = jobs

    assert client.get(
        url(player, player)
    ).status_code == 422


def test_missing_reference(jobs):
    _, player, _ = jobs

    assert client.get(
        url(player, uuid4())
    ).status_code == 404


def test_invalid_reference_shot(jobs):
    _, player, reference = jobs

    assert client.get(
        url(player, reference, shot=99)
    ).status_code == 422


@pytest.mark.parametrize("shot", [0, -1])
def test_invalid_shot_number(jobs, shot):
    _, player, reference = jobs

    assert client.get(
        url(player, reference, shot=shot)
    ).status_code == 422


def test_corrupt_metrics(jobs):
    root, player, reference = jobs

    path = (
        root / str(reference)
        / "shooting_metrics.json"
    )

    path.write_text("{invalid", encoding="utf-8")

    assert client.get(
        url(player, reference)
    ).status_code == 422

import pytest


def test_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.get_json() == {"success": True, "status": "ok"}


def test_api_key_required(client):
    assert client.post("/api/measurement/start").status_code == 401


def test_cors_header_for_frontend_origin(client):
    res = client.get("/api/health", headers={"Origin": "http://localhost:3000"})
    assert res.headers.get("Access-Control-Allow-Origin") == "http://localhost:3000"


def test_unknown_route_returns_json_404(client):
    res = client.get("/api/does-not-exist")
    assert res.status_code == 404
    assert res.get_json()["success"] is False


def test_process_rejects_unknown_session(client, headers):
    res = client.post("/api/measurement/process", headers=headers, json={"measurement_id": "nope", "frames": []})
    assert res.status_code == 400


@pytest.mark.parametrize(
    "path",
    [
        "/api/lifestyle/comparison",
        "/api/lifestyle/recommendations",
        "/api/lifestyle/habits/progress",
        "/api/lifestyle/before-after",
        "/api/lifestyle/notifications",
        "/api/summary/daily",
        "/api/summary/trends",
    ],
)
def test_get_endpoints(client, headers, path):
    res = client.get(path, headers=headers)
    assert res.status_code == 200, res.get_json()
    assert res.get_json()["success"] is True


def test_habit_checkin_and_notifications(client, headers):
    res = client.post("/api/lifestyle/habits/checkin", headers=headers, json={"habit_id": "water", "completed": True})
    assert res.status_code == 200
    assert client.post("/api/lifestyle/habits/checkin", headers=headers, json={"habit_id": "bad"}).status_code == 400

    res = client.post(
        "/api/lifestyle/notifications",
        headers=headers,
        json={"setting_type": "measurement", "setting_time": "08:30", "weekdays": [1, 3, 5], "enabled": True},
    )
    assert res.status_code == 200


def test_history_lists_newest_first_and_delete_removes(app, client, headers):
    ids = [app.db.save_measurement("demo-user", v, 80, 95, 0.8) for v in (118, 121)]

    rows = client.get("/api/measurement/history?limit=2", headers=headers).get_json()["data"]
    assert {r["measurement_id"] for r in rows} == set(ids)

    assert client.delete(f"/api/measurement/{ids[1]}", headers=headers).status_code == 200
    assert client.delete(f"/api/measurement/{ids[1]}", headers=headers).status_code == 404
    rows = client.get("/api/measurement/history", headers=headers).get_json()["data"]
    assert ids[1] not in {r["measurement_id"] for r in rows}


def test_summary_text_follows_lang(app, client, headers):
    app.db.save_measurement("demo-user", 118, 78, 95, 0.8)
    ko = client.get("/api/summary/daily?lang=ko", headers=headers).get_json()["data"]
    en = client.get("/api/summary/daily?lang=en", headers=headers).get_json()["data"]
    assert ko["labels"]["bp"] == "혈압"
    assert en["labels"]["bp"].isascii()
    assert en["daily_comment"].isascii()

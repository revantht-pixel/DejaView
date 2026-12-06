"""API + store + OTIO export, end to end on a tiny synthetic project (no LLM/CLIP)."""

import time

import opentimelineio as otio
import pytest
from fastapi.testclient import TestClient

from dejaview.spec import Move, ShotSize
from dejaview.synth import ClipSpec, make_clip


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DEJAVIEW_NO_LLM", "1")
    monkeypatch.setenv("DEJAVIEW_NO_CLIP", "1")
    import dejaview.store as store
    monkeypatch.setattr(store, "PROJECTS_DIR", tmp_path / "projects")
    from dejaview.api.app import app
    return TestClient(app)


def wait(client, job):
    for _ in range(300):
        j = client.get(f"/api/jobs/{job['id']}").json()
        if j["status"] != "running":
            return j
        time.sleep(0.1)
    raise TimeoutError


def test_full_flow(client, tmp_path):
    takes = tmp_path / "footage"
    make_clip(ClipSpec(shot_size=ShotSize.MS, subject_x=1 / 3, move=Move.PUSH_IN, duration_s=3), takes / "A001.mp4")
    make_clip(ClipSpec(shot_size=ShotSize.MS, subject_x=1 / 3, duration_s=3), takes / "A002.mp4")

    s = client.post("/api/projects", json={"name": "Test Shoot"}).json()
    slug = s["slug"]
    assert slug == "test-shoot"
    s = client.post(f"/api/projects/{slug}/panels/typed",
                    json={"shot_size": "MS", "subject": "left_third", "move": "push_in", "duration_s": 3}).json()
    assert s["panels"][0]["panel"] == 1

    j = wait(client, client.post(f"/api/projects/{slug}/import", json={"folder": str(takes)}).json())
    assert j["status"] == "done", j
    s = client.get(f"/api/projects/{slug}").json()
    status = {t["take_id"]: t["result"]["status"] for t in s["takes"]}
    assert status == {"A001": "pass", "A002": "fail"}
    a002 = next(t for t in s["takes"] if t["take_id"] == "A002")
    assert "push-in" in a002["result"]["fix"] and a002["view"]["show_details"]
    assert client.get(a002["keyframe_url"]).status_code == 200
    assert s["coverage"][0]["covered"] and s["coverage"][0]["best_take"] == "A001"

    # re-import is idempotent
    assert wait(client, client.post(f"/api/projects/{slug}/import", json={"folder": str(takes)}).json())["total"] == 0

    # keep it
    s = client.put(f"/api/projects/{slug}/takes/A002", json={"kept": True}).json()
    assert next(t for t in s["takes"] if t["take_id"] == "A002")["result"]["status"] == "kept"

    # editing the spec rechecks
    s = client.put(f"/api/projects/{slug}/panels/1", json={"move": "static"}).json()
    assert s["panels"][0]["source"] == "edited"
    assert next(t for t in s["takes"] if t["take_id"] == "A001")["result"]["status"] == "fail"
    s = client.put(f"/api/projects/{slug}/panels/1", json={"clear": ["move"]}).json()
    assert s["panels"][0]["move"] is None

    # pilot conditions hide details
    s = client.put(f"/api/projects/{slug}/settings", json={"condition": "none"}).json()
    assert all(not t["view"]["show_details"] for t in s["takes"])
    s = client.put(f"/api/projects/{slug}/settings", json={"condition": "generic"}).json()
    assert all(t["view"]["message"] for t in s["takes"])
    assert client.put(f"/api/projects/{slug}/settings", json={"condition": "bogus"}).status_code == 400

    # export
    e = client.post(f"/api/projects/{slug}/export").json()
    tl = otio.adapters.read_from_file(e["path"])
    assert len(tl.tracks[0]) == 1 and tl.tracks[0][0].name.startswith("P01")

    client.post(f"/api/projects/{slug}/events", json={"kind": "reshoot", "data": {"panel": 1}})
    kinds = [ev["kind"] for ev in client.get(f"/api/projects/{slug}/events").json()]
    assert "take_imported" in kinds and "reshoot" in kinds


def test_missing_panel_becomes_gap(client):
    slug = client.post("/api/projects", json={"name": "gap"}).json()["slug"]
    client.post(f"/api/projects/{slug}/panels/typed", json={"move": "static", "duration_s": 2, "notes": "wide"})
    e = client.post(f"/api/projects/{slug}/export").json()
    item = otio.adapters.read_from_file(e["path"]).tracks[0][0]
    assert isinstance(item, otio.schema.Gap) and "MISSING" in item.markers[0].name


def test_path_traversal_blocked(client):
    slug = client.post("/api/projects", json={"name": "sec"}).json()["slug"]
    assert client.get(f"/files/{slug}/../../../etc/passwd").status_code == 404

import asyncio
import json

import numpy as np
import pytest

from tarang.cli import _bench
from tarang.config import SceneConfig, default_config
from tarang.engine import SceneEngine
from tarang.record import Recorder, RecordingSource
from tarang.sources.simulator import SimulatorSource


def test_config_roundtrip_and_validation(tmp_path):
    cfg = default_config()
    d = cfg.to_dict()
    assert SceneConfig.from_dict(d).to_dict() == d
    d["links"].append({"id": "bad", "tx": "nope", "rx": "pi3b"})
    with pytest.raises(ValueError):
        SceneConfig.from_dict(d)
    p = tmp_path / "c.yaml"
    import yaml
    p.write_text(yaml.safe_dump(cfg.to_dict()))
    assert SceneConfig.load(p).name == cfg.name


def test_end_to_end_simulated_scene():
    r = asyncio.run(_bench(default_config(), seconds=40, people=2, radar=True, seed=7))
    assert r["presence_accuracy"] > 0.95
    assert r["person_detected_rate"] > 0.8
    assert r["position_error_median_m"] < 0.3
    assert any(abs(w[1] - 4.0) < 0.15 for w in r["walls_estimated"])


def test_scene_json_and_provenance():
    cfg = default_config()

    async def run():
        eng = SceneEngine(cfg)
        async for fr in SimulatorSource(cfg, realtime=False, duration_s=5).frames():
            eng.ingest(fr)
        return eng.tick()
    st = asyncio.run(run())
    j = json.loads(json.dumps(st.to_json()))
    assert j["provenance"] == ["simulated"]
    assert j["occupancy"]["shape"] == [27, 34]
    assert -1 in np.array(j["occupancy"]["values"])  # uncovered cells stay "unknown"
    assert j["csi_view"]["grid"] == "1x256@80MHz"


def test_record_and_replay(tmp_path):
    cfg = default_config()
    path = str(tmp_path / "r.jsonl.gz")

    async def rec():
        r = Recorder(path)
        async for fr in SimulatorSource(cfg, realtime=False, duration_s=1).frames():
            r.write(fr)
        return r.close()
    info = asyncio.run(rec())
    assert info["frames"] > 600

    async def play():
        return [f async for f in RecordingSource(path, realtime=False).frames()]
    frames = asyncio.run(play())
    assert len(frames) == info["frames"]
    assert frames[0].provenance == "simulated"          # never relabelled as a measurement
    assert frames[0].csi.dtype == np.complex64 and "truth" in frames[0].meta


def test_server_rest_and_websocket():
    from fastapi.testclient import TestClient
    from tarang.server.app import create_app
    cfg = default_config()
    cfg.processing.publish_hz = 20
    app = create_app(cfg)
    with TestClient(app) as c:
        assert c.get("/api/v1/health").json()["ok"]
        assert c.get("/").status_code == 200
        assert c.get("/static/app.js").status_code == 200
        from starlette.websockets import WebSocketDisconnect as _WSD
        with pytest.raises(_WSD):
            with c.websocket_connect("/ws/scene", headers={"origin": "http://evil.example"}) as ws:
                ws.receive_text()
        with c.websocket_connect("/ws/scene") as ws:
            msg = None
            for _ in range(60):
                m = json.loads(ws.receive_text())
                if m.get("csi_view"):
                    msg = m
                    break
            assert msg and msg["type"] == "scene" and "simulated" in msg["provenance"]
        assert c.post("/api/v1/sources", json={"type": "nope"}).status_code == 400
        assert c.post("/api/v1/record/start", json={"name": "/etc/x.jsonl.gz"}).status_code == 400
        assert c.post("/api/v1/record/start", json={"name": "../x.jsonl.gz"}).status_code == 400
        assert c.post("/api/v1/pose-model", json={"name": "\\\\evil\\share\\x.pt"}).status_code == 400
        r = c.post("/api/v1/record/start", json={"name": "pytest_rec.jsonl.gz"})
        assert r.status_code == 200
        assert c.post("/api/v1/record/stop").json()["frames"] >= 0
        assert c.post("/api/v1/calibrate").status_code == 200
        names = [s["name"] for s in c.get("/api/v1/sources").json()["running"]]
        assert c.delete(f"/api/v1/sources/{names[0]}").status_code == 200

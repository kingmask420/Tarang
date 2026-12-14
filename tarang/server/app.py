"""HTTP + WebSocket server and dashboard host.

REST (JSON)                              WebSocket
  GET  /api/v1/health                      /ws/scene   one {"type": "scene", ...} message per tick
  GET  /api/v1/scene      latest state
  GET  /api/v1/config     scene config
  GET  /api/v1/sources    source status
  POST /api/v1/sources    {"type": ..., ...}  start a source
  DELETE /api/v1/sources/{name}
  POST /api/v1/calibrate  room is empty -> RTI baseline
  POST /api/v1/view       {"link": id} choose the link shown in the CSI panels
  POST /api/v1/record/start {"path": "rec.jsonl.gz"}   /record/stop
  POST /api/v1/pose-model {"path": "model.pt"}
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from fastapi import Request

from ..config import SceneConfig
from ..engine import SceneEngine
from ..record import Recorder
from ..sources.registry import SOURCE_TYPES, build_source

DASHBOARD = Path(__file__).resolve().parent.parent / "dashboard"
MODELS_DIR = Path(os.environ.get("TARANG_MODELS", "models")).resolve()
RECORD_DIR = Path(os.environ.get("TARANG_RECORDINGS", "recordings")).resolve()


def _safe_path(base: Path, name: str, suffixes: tuple) -> Path:
    """Only plain relative names inside `base` - no absolute, UNC or '..' paths."""
    p = Path(name)
    if p.is_absolute() or name.startswith(("\\\\", "//")) or ".." in p.parts or not name.endswith(suffixes):
        raise HTTPException(400, f"path must be a relative *{suffixes[0]} name inside {base}")
    full = (base / p).resolve()
    if base not in full.parents and full != base:
        raise HTTPException(400, "path escapes the allowed directory")
    return full


def create_app(cfg: SceneConfig, pose_model: Optional[str] = None, autostart: bool = True) -> FastAPI:
    engine = SceneEngine(cfg, pose_model=pose_model)
    # each client gets a 1-slot queue (latest scene wins) and its own sender task, so one slow
    # browser never slows the publish loop or the other clients
    clients: Dict[WebSocket, asyncio.Queue] = {}
    state: Dict[str, Any] = {"recorder": None, "started": time.time()}
    token = os.environ.get("TARANG_TOKEN") or None

    def check_token(request: Request) -> None:
        if token and request.headers.get("x-tarang-token") != token:
            raise HTTPException(401, "missing or wrong X-Tarang-Token")

    def origin_ok(ws: WebSocket) -> bool:
        origin = ws.headers.get("origin")
        if not origin:
            return True                      # non-browser clients (python, curl)
        host = ws.headers.get("host", "")
        return origin.split("://", 1)[-1] == host

    async def broadcast(msg: Dict[str, Any]) -> None:
        if not clients:
            return
        txt = json.dumps(msg, separators=(",", ":"), allow_nan=False)
        for q in list(clients.values()):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(txt)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine.subscribers.append(broadcast)
        if autostart:
            for spec in cfg.sources:
                engine.start_source(build_source(spec, cfg))
        loop_task = asyncio.create_task(engine.publish_loop())
        yield
        loop_task.cancel()
        for s in list(engine.sources):
            engine.stop_source(s.name)
        if state["recorder"]:
            state["recorder"].close()

    app = FastAPI(title="Tarang", version="1.0.0", lifespan=lifespan)
    app.state.engine = engine
    app.mount("/static", StaticFiles(directory=str(DASHBOARD)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(DASHBOARD / "index.html")

    @app.get("/api/v1/health")
    async def health():
        return {"ok": True, "uptime_s": round(time.time() - state["started"], 1), "ticks": engine.ticks,
                "sources": len(engine.sources), "clients": len(clients), "auth": bool(token),
                "provenance": sorted(engine.provenance)}

    @app.get("/api/v1/scene")
    async def scene():
        return JSONResponse(engine.last_message or {"type": "scene", **engine.tick().to_json()})

    @app.get("/api/v1/config")
    async def config():
        return cfg.to_dict()

    @app.get("/api/v1/sources")
    async def sources():
        return {"types": SOURCE_TYPES,
                "running": [{**s.status(), "finished": getattr(s, "finished", False)} for s in engine.sources]}

    @app.post("/api/v1/sources")
    async def add_source(request: Request, spec: Dict[str, Any] = Body(...)):
        check_token(request)
        if "type" not in spec:
            raise HTTPException(400, "spec needs a 'type'")
        try:
            src = build_source(spec, cfg)
        except (TypeError, ValueError) as e:
            raise HTTPException(400, str(e))
        if any(s.name == src.name for s in engine.sources):
            raise HTTPException(409, f"source {src.name!r} already running")
        engine.start_source(src)
        return src.status()

    @app.delete("/api/v1/sources/{name:path}")
    async def del_source(name: str, request: Request):
        check_token(request)
        if not engine.stop_source(name):
            raise HTTPException(404, "no such source")
        return {"stopped": name}

    @app.post("/api/v1/calibrate")
    async def calibrate(request: Request):
        check_token(request)
        return engine.calibrate_empty()

    @app.post("/api/v1/view")
    async def view(body: Dict[str, Any] = Body(...)):
        engine.view_link = body.get("link")
        return {"view_link": engine.view_link}

    @app.post("/api/v1/record/start")
    async def record_start(request: Request, body: Dict[str, Any] = Body(default={})):
        check_token(request)
        if state["recorder"]:
            raise HTTPException(409, "already recording")
        name = body.get("name") or f"tarang_{time.strftime('%Y%m%d_%H%M%S')}.jsonl.gz"
        path = _safe_path(RECORD_DIR, name, (".jsonl.gz",))
        path.parent.mkdir(parents=True, exist_ok=True)
        rec = Recorder(str(path))
        state["recorder"] = rec
        engine.frame_hooks.append(rec.write)
        return {"recording": str(path)}

    @app.post("/api/v1/record/stop")
    async def record_stop(request: Request):
        check_token(request)
        rec = state["recorder"]
        if not rec:
            raise HTTPException(409, "not recording")
        engine.frame_hooks.remove(rec.write)
        state["recorder"] = None
        return rec.close()

    @app.post("/api/v1/pose-model")
    async def pose_model_ep(request: Request, body: Dict[str, Any] = Body(...)):
        check_token(request)
        path = _safe_path(MODELS_DIR, str(body.get("name", "")), (".pt",))
        if not path.is_file():
            raise HTTPException(404, f"no model {path.name} in {MODELS_DIR}")
        engine.load_pose_model(str(path))
        if engine.estimator is None:
            raise HTTPException(400, engine.pose_error or "failed")
        return {"loaded": path.name, "kind": engine.estimator.kind, "report": engine.estimator.report}

    @app.websocket("/ws/scene")
    async def ws_scene(ws: WebSocket):
        if not origin_ok(ws) or (token and ws.query_params.get("token") != token):
            await ws.close(code=1008)
            return
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=1)
        if engine.last_message:
            q.put_nowait(json.dumps(engine.last_message, separators=(",", ":"), allow_nan=False))
        clients[ws] = q

        async def sender():
            while True:
                await ws.send_text(await q.get())

        send_task = asyncio.create_task(sender())
        try:
            while True:
                msg = await ws.receive_text()
                try:
                    cmd = json.loads(msg)
                except ValueError:
                    continue
                if cmd.get("cmd") == "view":
                    v = cmd.get("link")
                    engine.view_link = v if isinstance(v, str) and len(v) <= 64 else None
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            clients.pop(ws, None)
            send_task.cancel()

    return app

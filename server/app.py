"""FastAPI Multi-Tenant Slip-and-Fall Monitoring Platform (100% Apache-2.0 Runtime).

Run locally:
  uvicorn server.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Set

import cv2
from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.predict import IMAGE_EXTS, SlipAndFallDetector
from src.stream_engine import CameraWorker, scan_archive_video

from .auth import create_access_token, decode_access_token, get_current_claims, hash_password, verify_password
from .database import Database
from .webhooks import dispatch_webhooks

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORAGE_DIR = os.environ.get("FALLGUARD_STORAGE_DIR", os.path.join(PROJECT_ROOT, "storage"))
DB_PATH = os.path.join(STORAGE_DIR, "fallguard.db")
CLIPS_DIR = os.path.join(STORAGE_DIR, "clips")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

os.makedirs(CLIPS_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

db = Database(DB_PATH)
app = FastAPI(title="FallGuard AI — Open-Source Slip-and-Fall Platform", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Lazy shared detector singleton (Apache-2.0 RTMPose + 6-Dataset Ensemble) ---
_detector_lock = threading.Lock()
_detector: Optional[SlipAndFallDetector] = None


def get_detector() -> SlipAndFallDetector:
    global _detector
    with _detector_lock:
        if _detector is None:
            pose_mode = os.environ.get("FALLGUARD_POSE_MODE", "lightweight")
            _detector = SlipAndFallDetector(pose_mode=pose_mode, threshold=0.60, load_static=False)
        return _detector


# --- WebSocket connection manager (isolated by org_id) ---
class AlertHub:
    def __init__(self) -> None:
        self._conns: Dict[str, Set[WebSocket]] = {}

    async def connect(self, org_id: str, ws: WebSocket) -> None:
        await ws.accept()
        self._conns.setdefault(org_id, set()).add(ws)

    def disconnect(self, org_id: str, ws: WebSocket) -> None:
        if org_id in self._conns:
            self._conns[org_id].discard(ws)

    async def broadcast(self, org_id: str, message: Dict[str, Any]) -> None:
        sockets = list(self._conns.get(org_id, ()))
        dead = []
        for ws in sockets:
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(org_id, ws)


hub = AlertHub()
workers: Dict[str, CameraWorker] = {}
_main_loop: Optional[asyncio.AbstractEventLoop] = None


def _handle_worker_incident(payload: Dict[str, Any]) -> None:
    """Callback fired from background CameraWorker thread whenever a fall/near-miss triggers."""
    inc = db.create_incident(payload)
    if _main_loop is not None and _main_loop.is_running():
        asyncio.run_coroutine_threadsafe(
            hub.broadcast(inc["org_id"], {"type": "incident", "data": inc}),
            _main_loop,
        )
        asyncio.run_coroutine_threadsafe(
            dispatch_webhooks(db, inc["org_id"], f"fall.{inc['tier'].lower()}", inc),
            _main_loop,
        )


def _seed_demo_account() -> None:
    """Create a default local admin & sample camera on first boot for instant out-of-the-box testing."""
    demo_email = "admin@fallguard.local"
    if db.get_user_by_email(demo_email) is not None:
        return
    org, _ = db.create_org_and_admin(
        org_name="Demo Safety Facility",
        email=demo_email,
        password_hash=hash_password("fallguard123"),
        full_name="Facility Admin",
    )
    sites = db.list_sites(org["id"])
    demo_video = os.path.join(PROJECT_ROOT, "artifacts", "demo_outputs", "sample_fall_clean.mp4")
    if not os.path.exists(demo_video):
        demo_video = os.path.join(PROJECT_ROOT, "artifacts", "demo_outputs", "fall-01_annotated.mp4")
    if os.path.exists(demo_video) and sites:
        db.create_camera(
            org_id=org["id"],
            site_id=sites[0]["id"],
            name="Hallway Demo Cam (Sample Fall Clip)",
            source_url=demo_video,
            threshold=0.60,
            critical_dwell_sec=2.0,
            target_fps=10.0,
            enable_motion_gate=True,
        )


@app.on_event("startup")
async def on_startup() -> None:
    global _main_loop
    _main_loop = asyncio.get_running_loop()
    _seed_demo_account()


@app.on_event("shutdown")
async def on_shutdown() -> None:
    for w in list(workers.values()):
        w.stop()
    workers.clear()


# --- Pydantic Schemas ---
class RegisterReq(BaseModel):
    org_name: str = Field(..., min_length=2, max_length=80)
    full_name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=4, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)


class LoginReq(BaseModel):
    email: str
    password: str


class SiteCreateReq(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    address: str = ""


class ExclusionZone(BaseModel):
    name: str = "Exclusion Zone"
    points: List[List[float]]  # [[x_norm, y_norm], ...] in [0, 1]


class CameraCreateReq(BaseModel):
    site_id: str
    name: str = Field(..., min_length=1, max_length=80)
    source_url: str = Field(..., min_length=1)
    threshold: float = Field(0.60, ge=0.1, le=0.95)
    critical_dwell_sec: float = Field(5.0, ge=0.5, le=60.0)
    target_fps: float = Field(10.0, ge=5.0, le=30.0)
    enable_motion_gate: bool = True
    exclusion_zones: List[ExclusionZone] = []


class CameraUpdateReq(BaseModel):
    name: Optional[str] = None
    source_url: Optional[str] = None
    threshold: Optional[float] = Field(None, ge=0.1, le=0.95)
    critical_dwell_sec: Optional[float] = Field(None, ge=0.5, le=60.0)
    target_fps: Optional[float] = Field(None, ge=5.0, le=30.0)
    enable_motion_gate: Optional[bool] = None
    exclusion_zones: Optional[List[ExclusionZone]] = None


class FeedbackReq(BaseModel):
    status: str = Field(..., pattern="^(CONFIRMED_FALL|FALSE_ALARM|PENDING)$")
    notes: str = ""


class WebhookCreateReq(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    url: str = Field(..., min_length=8)
    secret: Optional[str] = None


# --- Health ---
@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "backbone": "RTMPose-S + YOLOX-Tiny (Apache-2.0 ONNX)",
        "active_workers": sum(1 for w in workers.values() if w.status == "ONLINE"),
        "timestamp": time.time(),
    }


# --- Auth ---
@app.post("/api/auth/register")
def register(req: RegisterReq) -> Dict[str, Any]:
    if db.get_user_by_email(req.email):
        raise HTTPException(status_code=409, detail="Email already registered")
    org, user = db.create_org_and_admin(req.org_name, req.email, hash_password(req.password), req.full_name)
    token = create_access_token(user)
    return {"access_token": token, "token_type": "bearer", "user": user, "organization": org}


@app.post("/api/auth/login")
def login(req: LoginReq) -> Dict[str, Any]:
    user = db.get_user_by_email(req.email)
    if not user or not verify_password(req.password, user["password_hash"]):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")
    org = db.get_org(user["org_id"])
    safe_user = {k: v for k, v in user.items() if k != "password_hash"}
    return {"access_token": create_access_token(safe_user), "token_type": "bearer", "user": safe_user, "organization": org}


@app.get("/api/auth/me")
def me(claims: Dict[str, Any] = Depends(get_current_claims)) -> Dict[str, Any]:
    user = db.get_user_by_id(claims["sub"])
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    org = db.get_org(user["org_id"])
    safe_user = {k: v for k, v in user.items() if k != "password_hash"}
    return {"user": safe_user, "organization": org}


# --- Sites ---
@app.get("/api/sites")
def list_sites(claims: Dict[str, Any] = Depends(get_current_claims)) -> List[Dict[str, Any]]:
    return db.list_sites(claims["org_id"])


@app.post("/api/sites")
def create_site(req: SiteCreateReq, claims: Dict[str, Any] = Depends(get_current_claims)) -> Dict[str, Any]:
    return db.create_site(claims["org_id"], req.name, req.address)


# --- Cameras ---
@app.get("/api/cameras")
def list_cameras(claims: Dict[str, Any] = Depends(get_current_claims)) -> List[Dict[str, Any]]:
    cams = db.list_cameras(claims["org_id"])
    for c in cams:
        w = workers.get(c["id"])
        c["runtime"] = w.get_stats() if w else {"status": "STOPPED", "frames_processed": 0, "motion_savings_pct": 0.0, "active_tracks": 0}
    return cams


@app.post("/api/cameras")
def create_camera(req: CameraCreateReq, claims: Dict[str, Any] = Depends(get_current_claims)) -> Dict[str, Any]:
    return db.create_camera(
        org_id=claims["org_id"],
        site_id=req.site_id,
        name=req.name,
        source_url=req.source_url,
        threshold=req.threshold,
        critical_dwell_sec=req.critical_dwell_sec,
        target_fps=req.target_fps,
        enable_motion_gate=req.enable_motion_gate,
        exclusion_zones=[z.model_dump() for z in req.exclusion_zones],
    )


@app.patch("/api/cameras/{camera_id}")
def update_camera(
    camera_id: str, req: CameraUpdateReq, claims: Dict[str, Any] = Depends(get_current_claims)
) -> Dict[str, Any]:
    upd = req.model_dump(exclude_none=True)
    cam = db.update_camera(claims["org_id"], camera_id, upd)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    w = workers.get(camera_id)
    if w:
        w.update_config(
            threshold=upd.get("threshold"),
            critical_dwell_sec=upd.get("critical_dwell_sec"),
            exclusion_zones=upd.get("exclusion_zones"),
            enable_motion_gate=upd.get("enable_motion_gate"),
        )
    return cam


@app.delete("/api/cameras/{camera_id}")
def delete_camera(camera_id: str, claims: Dict[str, Any] = Depends(get_current_claims)) -> Dict[str, bool]:
    w = workers.pop(camera_id, None)
    if w:
        w.stop()
    ok = db.delete_camera(claims["org_id"], camera_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Camera not found")
    return {"deleted": True}


@app.post("/api/cameras/{camera_id}/start")
def start_camera(camera_id: str, claims: Dict[str, Any] = Depends(get_current_claims)) -> Dict[str, Any]:
    cam = db.get_camera(claims["org_id"], camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    existing = workers.get(camera_id)
    if existing and existing.status in ("ONLINE", "RECONNECTING"):
        return existing.get_stats()
    w = CameraWorker(
        camera_id=cam["id"],
        org_id=cam["org_id"],
        site_id=cam["site_id"],
        name=cam["name"],
        source_url=cam["source_url"],
        detector=get_detector(),
        clips_dir=CLIPS_DIR,
        on_incident=_handle_worker_incident,
        threshold=cam["threshold"],
        critical_dwell_sec=cam["critical_dwell_sec"],
        target_fps=cam["target_fps"],
        enable_motion_gate=cam["enable_motion_gate"],
        exclusion_zones=cam["exclusion_zones"],
        loop_file=True,
    )
    workers[camera_id] = w
    w.start()
    return {"camera_id": camera_id, "status": "STARTING"}


@app.post("/api/cameras/{camera_id}/stop")
def stop_camera(camera_id: str, claims: Dict[str, Any] = Depends(get_current_claims)) -> Dict[str, Any]:
    cam = db.get_camera(claims["org_id"], camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    w = workers.pop(camera_id, None)
    if w:
        w.stop()
    return {"camera_id": camera_id, "status": "STOPPED"}


@app.get("/api/cameras/{camera_id}/snapshot")
def camera_snapshot(
    camera_id: str,
    token: Optional[str] = Query(None),
    claims_hdr: Optional[Dict[str, Any]] = None,
) -> Response:
    """Return latest annotated JPEG frame (supports ?token= for <img> tags & zone-editor canvas)."""
    if not token:
        raise HTTPException(status_code=401, detail="Missing token query param")
    claims = decode_access_token(token)
    cam = db.get_camera(claims["org_id"], camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    w = workers.get(camera_id)
    if w:
        jpg = w.get_latest_jpeg()
        if jpg:
            return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    # Fallback: grab first frame from source so user can draw exclusion zones even when camera is stopped
    src = cam["source_url"]
    cap_src: Any = int(src) if src.isdigit() else src
    cap = cv2.VideoCapture(cap_src)
    ok, fr = cap.read()
    cap.release()
    if ok and fr is not None:
        ok_j, buf = cv2.imencode(".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok_j:
            return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    raise HTTPException(status_code=503, detail="No frame available from camera source")


# --- On-Demand Upload Analysis (Video or Image) ---
@app.post("/api/analyze/upload")
async def analyze_upload(
    file: UploadFile = File(...),
    frame_skip: int = Query(3, ge=1, le=6),
    threshold: float = Query(0.60, ge=0.1, le=0.95),
    claims: Dict[str, Any] = Depends(get_current_claims),
) -> Dict[str, Any]:
    ext = os.path.splitext(file.filename or "")[1].lower() or ".mp4"
    fd, tmp_path = tempfile.mkstemp(suffix=ext)
    os.close(fd)
    try:
        content = await file.read()
        with open(tmp_path, "wb") as f:
            f.write(content)
        det = get_detector()
        det.threshold = threshold
        if ext in IMAGE_EXTS:
            res = await asyncio.to_thread(det.predict_image, tmp_path)
        else:
            res = await asyncio.to_thread(det.predict_video, tmp_path, None, frame_skip)
        res.pop("timeline", None)
        res["filename"] = file.filename
        return res
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/analyze/archive")
async def analyze_archive_footage(
    file: UploadFile = File(...),
    camera_name: str = Query("Recorded Archive Footage"),
    target_fps: float = Query(10.0, ge=5.0, le=30.0),
    threshold: float = Query(0.60, ge=0.1, le=0.95),
    pre_entry_pad_sec: float = Query(1.0, ge=0.0, le=10.0),
    post_fall_pad_sec: float = Query(5.0, ge=0.5, le=30.0),
    claims: Dict[str, Any] = Depends(get_current_claims),
) -> Dict[str, Any]:
    """Fast non-real-time batch scan: skips frames + motion gates, then extracts FULL-FPS original clips
    starting 1s BEFORE the subject entered the frame, logs Incidents, and fires Webhooks + WebSocket alerts.
    """
    ext = os.path.splitext(file.filename or "")[1].lower() or ".mp4"
    fd, tmp_path = tempfile.mkstemp(suffix=ext)
    os.close(fd)
    try:
        content = await file.read()
        with open(tmp_path, "wb") as f:
            f.write(content)
        sites = db.list_sites(claims["org_id"])
        site_id = sites[0]["id"] if sites else "site_default"
        res = await asyncio.to_thread(
            scan_archive_video,
            video_path=tmp_path,
            detector=get_detector(),
            clips_dir=CLIPS_DIR,
            org_id=claims["org_id"],
            site_id=site_id,
            camera_id="archive_upload",
            camera_name=camera_name or (file.filename or "Archive Video"),
            target_fps=target_fps,
            threshold=threshold,
            pre_entry_pad_sec=pre_entry_pad_sec,
            post_fall_pad_sec=post_fall_pad_sec,
        )
        saved_incidents = []
        for inc_payload in res["incidents"]:
            inc = db.create_incident(inc_payload)
            saved_incidents.append(inc)
            await hub.broadcast(inc["org_id"], {"type": "incident", "data": inc})
            await dispatch_webhooks(db, inc["org_id"], f"fall.{inc['tier'].lower()}", inc)
        res["incidents"] = saved_incidents
        res["filename"] = file.filename
        return res
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# --- Incidents & Confirm/False-Alarm Feedback Loop ---
@app.get("/api/incidents")
def list_incidents(
    limit: int = Query(100, ge=1, le=500),
    claims: Dict[str, Any] = Depends(get_current_claims),
) -> List[Dict[str, Any]]:
    return db.list_incidents(claims["org_id"], limit=limit)


@app.post("/api/incidents/{incident_id}/feedback")
def submit_feedback(
    incident_id: str,
    req: FeedbackReq,
    claims: Dict[str, Any] = Depends(get_current_claims),
) -> Dict[str, Any]:
    inc = db.set_incident_feedback(claims["org_id"], incident_id, req.status, req.notes)
    if not inc:
        raise HTTPException(status_code=404, detail="Incident not found")
    return inc


@app.get("/api/incidents/export-feedback")
def export_feedback(claims: Dict[str, Any] = Depends(get_current_claims)) -> PlainTextResponse:
    """Export labeled Confirm Fall / False Alarm incidents as JSONL for continuous retraining."""
    incs = [i for i in db.list_incidents(claims["org_id"], limit=1000) if i["feedback_status"] != "PENDING"]
    lines = [json.dumps(i) for i in incs]
    return PlainTextResponse("\n".join(lines) + ("\n" if lines else ""), media_type="application/x-ndjson")


# --- Webhooks ---
@app.get("/api/webhooks")
def list_webhooks(claims: Dict[str, Any] = Depends(get_current_claims)) -> List[Dict[str, Any]]:
    return db.list_webhooks(claims["org_id"])


@app.post("/api/webhooks")
def create_webhook(req: WebhookCreateReq, claims: Dict[str, Any] = Depends(get_current_claims)) -> Dict[str, Any]:
    return db.create_webhook(claims["org_id"], req.name, req.url, req.secret)


@app.delete("/api/webhooks/{webhook_id}")
def delete_webhook(webhook_id: str, claims: Dict[str, Any] = Depends(get_current_claims)) -> Dict[str, bool]:
    if not db.delete_webhook(claims["org_id"], webhook_id):
        raise HTTPException(status_code=404, detail="Webhook not found")
    return {"deleted": True}


@app.post("/api/webhooks/test")
async def test_webhooks(claims: Dict[str, Any] = Depends(get_current_claims)) -> Dict[str, Any]:
    res = await dispatch_webhooks(
        db,
        claims["org_id"],
        "fall.test",
        {"message": "FallGuard signed webhook test ping", "org_id": claims["org_id"]},
    )
    return {"deliveries": res}


# --- Real-Time WebSocket Alerts ---
@app.websocket("/ws/alerts")
async def ws_alerts(ws: WebSocket, token: str = Query(...)) -> None:
    try:
        claims = decode_access_token(token)
    except HTTPException:
        await ws.close(code=4401)
        return
    org_id = claims["org_id"]
    await hub.connect(org_id, ws)
    try:
        while True:
            # Keep alive; client may send "ping"
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_json({"type": "pong", "ts": time.time()})
    except WebSocketDisconnect:
        hub.disconnect(org_id, ws)


# --- Static Files & Incident Clips ---
app.mount("/clips", StaticFiles(directory=CLIPS_DIR), name="clips")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

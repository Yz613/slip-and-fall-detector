"""Comprehensive End-to-End Platform Tests (100% Apache-2.0 Runtime + FastAPI + Auth + Zones + Webhooks)."""

from __future__ import annotations

import glob
import os
import tempfile

import cv2
from fastapi.testclient import TestClient

from server.app import app, get_detector
from server.webhooks import sign_payload
from src.stream_engine import FallStreamProcessor


def test_zero_agpl_imports() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for sub in ("src", "server"):
        for py in glob.glob(os.path.join(root, sub, "*.py")):
            with open(py) as f:
                txt = f.read()
            assert "import ultralytics" not in txt and "from ultralytics" not in txt, f"Found AGPL ultralytics import in {py}"
    print("[PASS] Zero AGPL / Ultralytics imports across src/ and server/")


def test_stream_engine_motion_zones_and_dwell() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    imgs = sorted(glob.glob(os.path.join(root, "data/raw_urfd/fall-01/**/*.png"), recursive=True))[::3]
    det = get_detector()

    # 1. Normal detection -> MUST catch fall & export 15s MP4 clip
    proc = FallStreamProcessor(detector=det, target_fps=10.0, threshold=0.55, critical_dwell_sec=1.0, enable_motion_gate=True)
    alerts = []
    t_sim = 1000.0
    for p in imgs:
        fr = cv2.imread(p)
        _, al = proc.process_frame(fr, timestamp=t_sim)
        alerts.extend(al)
        t_sim += 0.1
    alerts.extend(proc.flush_active_falls(timestamp=t_sim))
    assert len(alerts) >= 1, "Expected fall alert on fall-01!"
    with tempfile.TemporaryDirectory() as td:
        mp4, jpg = os.path.join(td, "clip.mp4"), os.path.join(td, "thumb.jpg")
        assert proc.export_clip_snapshot(mp4, jpg)
        assert os.path.getsize(mp4) > 10_000 and os.path.getsize(jpg) > 5_000
    print(f"[PASS] Stream engine detected {alerts[0]['tier']} (prob={alerts[0]['probability']}) & exported MP4 clip")

    # 2. Full-frame exclusion zone -> MUST suppress the exact same fall!
    full_zone = [{"name": "Test Bed", "points": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}]
    proc_ex = FallStreamProcessor(detector=det, target_fps=10.0, threshold=0.55, critical_dwell_sec=1.0, exclusion_zones=full_zone)
    ex_alerts = []
    t_sim = 2000.0
    for p in imgs:
        fr = cv2.imread(p)
        _, al = proc_ex.process_frame(fr, timestamp=t_sim)
        ex_alerts.extend(al)
        t_sim += 0.1
    ex_alerts.extend(proc_ex.flush_active_falls(timestamp=t_sim))
    assert len(ex_alerts) == 0, f"Exclusion zone failed to suppress alert: {ex_alerts}"
    print("[PASS] Exclusion-zone polygon suppressed fall alert cleanly")

    # 3. Motion gate on static frames -> MUST skip static frames
    static_fr = cv2.imread(imgs[0])
    proc_mg = FallStreamProcessor(detector=det, target_fps=10.0, enable_motion_gate=True)
    for i in range(25):
        proc_mg.process_frame(static_fr, timestamp=3000.0 + i * 0.1)
    assert proc_mg.frames_skipped_motion >= 10, f"Expected motion gate skips, got {proc_mg.frames_skipped_motion}"
    print(f"[PASS] Motion gate skipped {proc_mg.frames_skipped_motion}/25 static frames")


def test_fastapi_multitenant_platform() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with TestClient(app) as client:
        # Health & static UI
        r = client.get("/api/health")
        assert r.status_code == 200 and "RTMPose" in r.json()["backbone"]
        assert client.get("/").status_code == 200

        # Login seeded demo admin
        r = client.post("/api/auth/login", json={"email": "admin@fallguard.local", "password": "fallguard123"})
        assert r.status_code == 200
        tok = r.json()["access_token"]
        hdr = {"Authorization": f"Bearer {tok}"}

        # Verify multi-tenant org isolation: create second org & ensure it cannot see Org 1's cameras
        r2 = client.post("/api/auth/register", json={
            "org_name": "Isolated Clinic",
            "full_name": "Dr Test",
            "email": f"iso_{os.getpid()}@clinic.test",
            "password": "password123",
        })
        assert r2.status_code in (200, 409)
        if r2.status_code == 200:
            hdr2 = {"Authorization": f"Bearer {r2.json()['access_token']}"}
            assert client.get("/api/cameras", headers=hdr2).json() == []
            print("[PASS] Multi-tenant JWT org isolation verified")

        # Sites & Cameras CRUD + Exclusion Zones PATCH
        sites = client.get("/api/sites", headers=hdr).json()
        assert len(sites) >= 1
        demo_vid = os.path.join(root, "artifacts/demo_outputs/fall-01_annotated.mp4")
        cam = client.post("/api/cameras", headers=hdr, json={
            "site_id": sites[0]["id"],
            "name": "Test Corridor",
            "source_url": demo_vid,
            "threshold": 0.60,
            "critical_dwell_sec": 3.0,
        }).json()
        assert cam["id"].startswith("cam_")

        upd = client.patch(f"/api/cameras/{cam['id']}", headers=hdr, json={
            "exclusion_zones": [{"name": "Sofa", "points": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.9], [0.1, 0.9]]}]
        }).json()
        assert len(upd["exclusion_zones"]) == 1

        # Snapshot endpoint (powers zone editor canvas)
        snap = client.get(f"/api/cameras/{cam['id']}/snapshot?token={tok}")
        assert snap.status_code == 200 and snap.headers["content-type"] == "image/jpeg"

        # Upload static image instant analysis (Apache-2.0 DINOv2 + RTMPose)
        sample_img = os.path.join(root, "artifacts/demo_outputs/fall001_annotated.jpg")
        with open(sample_img, "rb") as f:
            up = client.post("/api/analyze/upload", headers=hdr, files={"file": ("fall001.jpg", f, "image/jpeg")})
        assert up.status_code == 200 and up.json()["is_fall"] is True

        # Webhook CRUD + HMAC signature check
        wh = client.post("/api/webhooks", headers=hdr, json={"name": "Ops Hook", "url": "https://example.com/hook"}).json()
        assert wh["secret"].startswith("whsec_")
        sig = sign_payload(wh["secret"], b'{"event":"fall.critical_fall"}', "1700000000")
        assert sig.startswith("t=1700000000,v1=")
        assert client.delete(f"/api/webhooks/{wh['id']}", headers=hdr).json()["deleted"] is True

        # WebSocket alert connection
        with client.websocket_connect(f"/ws/alerts?token={tok}") as ws:
            ws.send_text("ping")
            pong = ws.receive_json()
            assert pong["type"] == "pong"

        # Cleanup test camera
        assert client.delete(f"/api/cameras/{cam['id']}", headers=hdr).json()["deleted"] is True
        print("[PASS] Full FastAPI Auth + Sites + Cameras + Zones + Upload + Webhooks + WebSocket E2E passed!")


if __name__ == "__main__":
    test_zero_agpl_imports()
    test_stream_engine_motion_zones_and_dwell()
    test_fastapi_multitenant_platform()
    print("\nALL PLATFORM END-TO-END TESTS PASSED!")

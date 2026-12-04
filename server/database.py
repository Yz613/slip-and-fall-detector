"""SQLite multi-tenant persistence layer (Organizations -> Users / Sites -> Cameras -> Incidents / Webhooks)."""

from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional


class Database:
    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS organizations (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    org_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'admin',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sites (
                    id TEXT PRIMARY KEY,
                    org_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    address TEXT DEFAULT '',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cameras (
                    id TEXT PRIMARY KEY,
                    org_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
                    site_id TEXT NOT NULL REFERENCES sites(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    threshold REAL NOT NULL DEFAULT 0.60,
                    critical_dwell_sec REAL NOT NULL DEFAULT 5.0,
                    target_fps REAL NOT NULL DEFAULT 10.0,
                    enable_motion_gate INTEGER NOT NULL DEFAULT 1,
                    exclusion_zones_json TEXT NOT NULL DEFAULT '[]',
                    auto_start INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS incidents (
                    id TEXT PRIMARY KEY,
                    org_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
                    site_id TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    camera_name TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    track_id INTEGER NOT NULL DEFAULT 0,
                    probability REAL NOT NULL,
                    dwell_seconds REAL NOT NULL DEFAULT 0.0,
                    clip_path TEXT,
                    thumb_path TEXT,
                    feedback_status TEXT NOT NULL DEFAULT 'PENDING',
                    feedback_notes TEXT DEFAULT '',
                    feedback_at REAL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS webhooks (
                    id TEXT PRIMARY KEY,
                    org_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    url TEXT NOT NULL,
                    secret TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    last_status INTEGER,
                    last_sent_at REAL,
                    created_at REAL NOT NULL
                );
                """
            )

    # --- Organizations & Users ---
    def create_org_and_admin(
        self, org_name: str, email: str, password_hash: str, full_name: str
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        now = time.time()
        org_id = f"org_{uuid.uuid4().hex[:10]}"
        user_id = f"usr_{uuid.uuid4().hex[:10]}"
        site_id = f"site_{uuid.uuid4().hex[:10]}"
        with self.connect() as conn:
            conn.execute("INSERT INTO organizations VALUES (?, ?, ?)", (org_id, org_name, now))
            conn.execute(
                "INSERT INTO users VALUES (?, ?, ?, ?, ?, 'admin', ?)",
                (user_id, org_id, email.lower().strip(), password_hash, full_name, now),
            )
            conn.execute(
                "INSERT INTO sites VALUES (?, ?, ?, ?, ?)",
                (site_id, org_id, "Main Facility", "", now),
            )
        return (
            {"id": org_id, "name": org_name, "created_at": now},
            {"id": user_id, "org_id": org_id, "email": email.lower().strip(), "full_name": full_name, "role": "admin"},
        )

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (email.lower().strip(),)).fetchone()
            return dict(row) if row else None

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return dict(row) if row else None

    def get_org(self, org_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM organizations WHERE id = ?", (org_id,)).fetchone()
            return dict(row) if row else None

    # --- Sites ---
    def list_sites(self, org_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM sites WHERE org_id = ? ORDER BY created_at ASC", (org_id,)).fetchall()
            return [dict(r) for r in rows]

    def create_site(self, org_id: str, name: str, address: str = "") -> Dict[str, Any]:
        sid = f"site_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self.connect() as conn:
            conn.execute("INSERT INTO sites VALUES (?, ?, ?, ?, ?)", (sid, org_id, name, address, now))
        return {"id": sid, "org_id": org_id, "name": name, "address": address, "created_at": now}

    # --- Cameras ---
    def _row_to_cam(self, r: sqlite3.Row) -> Dict[str, Any]:
        d = dict(r)
        d["enable_motion_gate"] = bool(d["enable_motion_gate"])
        d["auto_start"] = bool(d["auto_start"])
        try:
            d["exclusion_zones"] = json.loads(d.pop("exclusion_zones_json"))
        except Exception:
            d["exclusion_zones"] = []
        return d

    def list_cameras(self, org_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM cameras WHERE org_id = ? ORDER BY created_at ASC", (org_id,)).fetchall()
            return [self._row_to_cam(r) for r in rows]

    def get_camera(self, org_id: str, camera_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM cameras WHERE org_id = ? AND id = ?", (org_id, camera_id)).fetchone()
            return self._row_to_cam(row) if row else None

    def create_camera(
        self,
        org_id: str,
        site_id: str,
        name: str,
        source_url: str,
        threshold: float = 0.60,
        critical_dwell_sec: float = 5.0,
        target_fps: float = 10.0,
        enable_motion_gate: bool = True,
        exclusion_zones: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        cid = f"cam_{uuid.uuid4().hex[:10]}"
        now = time.time()
        zones_json = json.dumps(exclusion_zones or [])
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO cameras VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)",
                (cid, org_id, site_id, name, source_url, threshold, critical_dwell_sec, target_fps, int(enable_motion_gate), zones_json, now),
            )
        return self.get_camera(org_id, cid)  # type: ignore

    def update_camera(self, org_id: str, camera_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        cam = self.get_camera(org_id, camera_id)
        if not cam:
            return None
        fields = []
        vals: List[Any] = []
        mapping = {
            "name": "name",
            "source_url": "source_url",
            "threshold": "threshold",
            "critical_dwell_sec": "critical_dwell_sec",
            "target_fps": "target_fps",
            "enable_motion_gate": "enable_motion_gate",
            "exclusion_zones": "exclusion_zones_json",
        }
        for k, col in mapping.items():
            if k in updates and updates[k] is not None:
                v = updates[k]
                if k == "exclusion_zones":
                    v = json.dumps(v)
                elif k == "enable_motion_gate":
                    v = int(bool(v))
                fields.append(f"{col} = ?")
                vals.append(v)
        if fields:
            vals.extend([org_id, camera_id])
            with self.connect() as conn:
                conn.execute(f"UPDATE cameras SET {', '.join(fields)} WHERE org_id = ? AND id = ?", vals)
        return self.get_camera(org_id, camera_id)

    def delete_camera(self, org_id: str, camera_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM cameras WHERE org_id = ? AND id = ?", (org_id, camera_id))
            return cur.rowcount > 0

    # --- Incidents & Feedback Loop ---
    def create_incident(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        now = float(payload.get("timestamp") or time.time())
        inc_id = payload.get("id") or f"inc_{uuid.uuid4().hex[:12]}"
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO incidents
                   (id, org_id, site_id, camera_id, camera_name, tier, track_id, probability, dwell_seconds,
                    clip_path, thumb_path, feedback_status, feedback_notes, feedback_at, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', '', NULL, ?)""",
                (
                    inc_id,
                    payload["org_id"],
                    payload["site_id"],
                    payload["camera_id"],
                    payload["camera_name"],
                    payload["tier"],
                    int(payload.get("track_id", 0)),
                    float(payload["probability"]),
                    float(payload.get("dwell_seconds", 0.0)),
                    payload.get("clip_path"),
                    payload.get("thumb_path"),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM incidents WHERE id = ?", (inc_id,)).fetchone()
            return dict(row)

    def list_incidents(self, org_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM incidents WHERE org_id = ? ORDER BY created_at DESC LIMIT ?",
                (org_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def set_incident_feedback(
        self, org_id: str, incident_id: str, status: str, notes: str = ""
    ) -> Optional[Dict[str, Any]]:
        now = time.time()
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE incidents SET feedback_status = ?, feedback_notes = ?, feedback_at = ? WHERE org_id = ? AND id = ?",
                (status, notes, now, org_id, incident_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,)).fetchone()
            return dict(row)

    # --- Webhooks ---
    def list_webhooks(self, org_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM webhooks WHERE org_id = ? ORDER BY created_at ASC", (org_id,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["enabled"] = bool(d["enabled"])
                out.append(d)
            return out

    def create_webhook(self, org_id: str, name: str, url: str, secret: Optional[str] = None) -> Dict[str, Any]:
        wid = f"wh_{uuid.uuid4().hex[:10]}"
        sec = secret or f"whsec_{uuid.uuid4().hex}"
        now = time.time()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO webhooks VALUES (?, ?, ?, ?, ?, 1, NULL, NULL, ?)",
                (wid, org_id, name, url, sec, now),
            )
        return {"id": wid, "org_id": org_id, "name": name, "url": url, "secret": sec, "enabled": True, "created_at": now}

    def update_webhook_delivery(self, webhook_id: str, status_code: int) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE webhooks SET last_status = ?, last_sent_at = ? WHERE id = ?",
                (status_code, time.time(), webhook_id),
            )

    def delete_webhook(self, org_id: str, webhook_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM webhooks WHERE org_id = ? AND id = ?", (org_id, webhook_id))
            return cur.rowcount > 0

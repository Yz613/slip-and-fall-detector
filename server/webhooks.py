"""HMAC-SHA256 signed webhook dispatcher with retry and delivery tracking."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Any, Dict, List

import httpx

from .database import Database


def sign_payload(secret: str, body_bytes: bytes, timestamp: str) -> str:
    msg = f"{timestamp}.".encode("utf-8") + body_bytes
    sig = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return f"t={timestamp},v1={sig}"


async def dispatch_webhooks(db: Database, org_id: str, event_type: str, data: Dict[str, Any]) -> List[Dict[str, Any]]:
    hooks = [h for h in db.list_webhooks(org_id) if h.get("enabled")]
    if not hooks:
        return []

    envelope = {
        "event": event_type,
        "timestamp": time.time(),
        "data": data,
    }
    body_bytes = json.dumps(envelope, separators=(",", ":")).encode("utf-8")
    ts_str = str(int(time.time()))

    results = []
    async with httpx.AsyncClient(timeout=6.0) as client:
        for h in hooks:
            sig = sign_payload(h["secret"], body_bytes, ts_str)
            headers = {
                "Content-Type": "application/json",
                "X-FallGuard-Event": event_type,
                "X-FallGuard-Signature": sig,
            }
            status_code = 0
            for attempt in range(2):
                try:
                    resp = await client.post(h["url"], content=body_bytes, headers=headers)
                    status_code = resp.status_code
                    if 200 <= status_code < 300:
                        break
                except Exception:
                    status_code = 0
            db.update_webhook_delivery(h["id"], status_code)
            results.append({"webhook_id": h["id"], "url": h["url"], "status_code": status_code})
    return results

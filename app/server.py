"""FastAPI app: static client, the duplex WebSocket transport, and metrics."""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import ROOT, settings
from .events import now
from .metrics import GLOBAL
from .protocol import ProtocolError, decode
from .session import Session

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("server")

app = FastAPI(title="Realtime Multimodal Voice Agent")
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")
SESSIONS: dict[str, Session] = {}


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/healthz")
async def healthz() -> dict:
    from .providers import describe
    return {"ok": True, "sessions": len(SESSIONS), "providers": describe()}


@app.get("/metrics")
async def metrics() -> JSONResponse:
    return JSONResponse({"global": GLOBAL.summary(),
                         "sessions": {k: s.health() for k, s in SESSIONS.items()}})


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    send_lock = asyncio.Lock()

    async def send_json(msg: dict) -> None:
        async with send_lock:
            await ws.send_text(json.dumps(msg))

    async def send_bytes(data: bytes) -> None:
        async with send_lock:
            await ws.send_bytes(data)

    session = Session(send_json, settings, metrics=GLOBAL, send_bytes=send_bytes)
    SESSIONS[session.id] = session
    session.start()
    await send_json({"type": "hello", "session": session.id,
                     "audio": {"rate": settings.vad.sample_rate, "format": "s16le"},
                     "tts": {"rate": session.agent.tts.sample_rate if session.agent else 24000}})
    log.info("session %s connected", session.id)
    last_rx = now()

    async def heartbeat() -> None:
        while True:
            await asyncio.sleep(settings.transport.heartbeat_s)
            if now() - last_rx > settings.transport.idle_timeout_s:
                log.warning("session %s idle, closing", session.id)
                await ws.close(code=1001)
                return
            await send_json({"type": "ping", "t": now() * 1000})

    hb = asyncio.create_task(heartbeat())
    reason = "client_closed"
    try:
        while True:
            msg = await ws.receive()
            last_rx = now()
            if msg["type"] == "websocket.disconnect":
                break
            if (data := msg.get("bytes")) is not None:
                try:
                    session.ingest(decode(data))
                except ProtocolError as e:
                    GLOBAL.inc("protocol_errors")
                    log.debug("bad frame: %s", e)
            elif (text := msg.get("text")) is not None:
                await handle_control(session, text, send_json)
    except WebSocketDisconnect:
        pass
    except Exception:
        reason = "error"
        log.exception("session %s transport error", session.id)
    finally:
        hb.cancel()
        await session.close(reason)
        SESSIONS.pop(session.id, None)
        log.info("session %s closed (%s) %s", session.id, reason, session.health())


async def handle_control(session: Session, text: str, send_json) -> None:
    try:
        msg = json.loads(text)
    except json.JSONDecodeError:
        GLOBAL.inc("protocol_errors")
        return
    kind = msg.get("type")
    if kind == "pong":
        GLOBAL.observe("ws_rtt_ms", now() * 1000 - float(msg.get("t", 0)))
    elif kind == "stats":
        await send_json({"type": "stats", **session.health(), "metrics": GLOBAL.summary()})
    else:
        from .events import ClientControl
        session.bus.publish(ClientControl(kind=str(kind), payload=msg))

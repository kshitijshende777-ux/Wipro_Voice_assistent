"""Binary wire protocol for the single duplex WebSocket.

Binary frame layout (little endian):
    u8  kind        0x01 audio (client->server)  PCM16 mono 16 kHz
                    0x02 video (client->server)  JPEG
                    0x11 tts audio (server->client) PCM16 mono 24 kHz
    u32 seq         per-kind sequence number (gap detection)
    f64 ts_ms       sender clock in ms (performance.now() on the browser)
    ... payload

Control messages are JSON text frames: {"type": "...", ...}.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

HEADER = struct.Struct("<BId")
KIND_AUDIO = 0x01
KIND_VIDEO = 0x02
KIND_TTS = 0x11


@dataclass(slots=True)
class Packet:
    kind: int
    seq: int
    ts_ms: float
    payload: bytes


class ProtocolError(ValueError):
    pass


def encode(kind: int, seq: int, ts_ms: float, payload: bytes) -> bytes:
    return HEADER.pack(kind, seq & 0xFFFFFFFF, ts_ms) + payload


def decode(buf: bytes) -> Packet:
    if len(buf) < HEADER.size:
        raise ProtocolError(f"frame too short ({len(buf)} bytes)")
    kind, seq, ts = HEADER.unpack_from(buf)
    if kind not in (KIND_AUDIO, KIND_VIDEO, KIND_TTS):
        raise ProtocolError(f"unknown kind 0x{kind:02x}")
    payload = bytes(buf[HEADER.size:])
    if kind == KIND_AUDIO and len(payload) % 2:
        raise ProtocolError("odd-length PCM16 payload")
    return Packet(kind, seq, ts, payload)

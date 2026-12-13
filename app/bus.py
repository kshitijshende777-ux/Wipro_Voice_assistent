"""A small asyncio pub/sub bus.

Each subscriber gets its own bounded queue, so a slow consumer can never block
the producer (the transport read loop). Overflow policy is per subscriber:
'drop_oldest' for lossy real-time media, 'block' for must-deliver control flow.
"""
from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from typing import Any, AsyncIterator, Literal

from .events import Event

log = logging.getLogger(__name__)
Policy = Literal["drop_oldest", "block"]


class Subscription:
    def __init__(self, bus: "EventBus", types: tuple[type[Event], ...], maxsize: int, policy: Policy):
        self.bus, self.types, self.policy = bus, types, policy
        self.queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)
        self.dropped = 0

    def offer(self, ev: Event) -> None:
        try:
            self.queue.put_nowait(ev)
        except asyncio.QueueFull:
            if self.policy == "drop_oldest":
                self.queue.get_nowait()
                self.queue.put_nowait(ev)
                self.dropped += 1
            else:  # block: hand off to a task so publish() itself never awaits
                asyncio.get_running_loop().create_task(self.queue.put(ev))

    async def get(self) -> Event:
        return await self.queue.get()

    def __aiter__(self) -> AsyncIterator[Event]:
        return self._iter()

    async def _iter(self) -> AsyncIterator[Event]:
        while True:
            yield await self.queue.get()

    def close(self) -> None:
        self.bus._unsubscribe(self)


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[type[Event], list[Subscription]] = defaultdict(list)
        self.counts: dict[str, int] = defaultdict(int)

    def subscribe(self, *types: type[Event], maxsize: int = 256, policy: Policy = "block") -> Subscription:
        sub = Subscription(self, types, maxsize, policy)
        for t in types:
            self._subs[t].append(sub)
        return sub

    def _unsubscribe(self, sub: Subscription) -> None:
        for t in sub.types:
            if sub in self._subs[t]:
                self._subs[t].remove(sub)

    def publish(self, ev: Event) -> None:
        """Non-blocking fan-out. Safe to call from any coroutine on the loop."""
        self.counts[type(ev).__name__] += 1
        for sub in self._subs.get(type(ev), ()):
            sub.offer(ev)

    def stats(self) -> dict[str, Any]:
        dropped = {
            f"{t.__name__}->{i}": s.dropped
            for t, subs in self._subs.items() for i, s in enumerate(subs) if s.dropped
        }
        return {"published": dict(self.counts), "dropped": dropped}

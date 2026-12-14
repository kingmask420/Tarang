"""Source plugin interface.

A source yields CsiFrame / RadarFrame / CellularFrame / PoseFrame objects. Add new hardware by
subclassing `Source` and registering it in `tarang.sources.registry`.
"""
from __future__ import annotations

import asyncio
from typing import AsyncIterator, Union

from ..types import CellularFrame, CsiFrame, PoseFrame, RadarFrame

Frame = Union[CsiFrame, RadarFrame, CellularFrame, PoseFrame]


class Source:
    kind: str = "base"
    provenance: str = "live"

    def __init__(self, name: str | None = None):
        self.name = name or self.kind
        self.frames_out = 0
        self.errors = 0
        self.last_error: str | None = None
        self._stop = asyncio.Event() if _has_loop() else None

    async def frames(self) -> AsyncIterator[Frame]:  # pragma: no cover - interface
        raise NotImplementedError
        yield  # noqa

    def stop(self) -> None:
        if self._stop is None:
            self._stop = asyncio.Event()
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop is not None and self._stop.is_set()

    def status(self) -> dict:
        return {"name": self.name, "kind": self.kind, "provenance": self.provenance,
                "frames": self.frames_out, "errors": self.errors, "last_error": self.last_error}


def _has_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False

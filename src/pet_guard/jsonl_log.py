"""Append-only local event log. One JSON object per line, flushed every write."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from pet_guard.events import Event

log = logging.getLogger(__name__)


class JsonlLog:
    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def write(self, event: Event) -> None:
        line = json.dumps(event.to_dict(), separators=(",", ":"))
        try:
            self._fh.write(line + "\n")
            self._fh.flush()
        except OSError:
            log.exception("failed to append %s", self.path)

    def close(self) -> None:
        try:
            self._fh.close()
        except OSError:
            log.warning("failed to close %s", self.path)

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import SOURCES_JSON


@dataclass
class Source:
    source_id: str
    pubid: str | None
    title: str
    text: str
    demo: bool = False
    event_time: str | None = None
    year: int | None = None
    extra: dict = field(default_factory=dict)

    @property
    def display_id(self) -> str:
        if self.pubid:
            return f"PMID {self.pubid}"
        return self.source_id

    def snippet(self, quote: str | None = None, width: int = 520) -> str:
        text = " ".join(self.text.split())
        if not quote:
            return text[:width] + ("..." if len(text) > width else "")
        quote = " ".join(quote.split())
        index = text.lower().find(quote.lower())
        if index < 0:
            return (quote[:width] + "...") if len(quote) > width else quote
        start = max(0, index - width // 3)
        end = min(len(text), index + len(quote) + width // 2)
        prefix = "..." if start else ""
        suffix = "..." if end < len(text) else ""
        return f"{prefix}{text[start:end]}{suffix}"


class SourceRegistry:
    def __init__(self, path: Path = SOURCES_JSON) -> None:
        self.path = path
        self._sources: dict[str, Source] = {}
        self._by_text: dict[str, str] = {}
        self._blob: str | None = None

    def load(self) -> "SourceRegistry":
        if self.path.exists():
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            for item in payload.get("sources", []):
                source = Source(**item)
                self._sources[source.source_id] = source
                self._by_text[self._key(source.text)] = source.source_id
        return self

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "count": len(self._sources),
            "sources": [asdict(source) for source in self._sources.values()],
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
        )

    @staticmethod
    def _key(text: str) -> str:
        return " ".join(text.lower().split())[:500]

    def register(self, source: Source) -> None:
        self._sources[source.source_id] = source
        self._by_text[self._key(source.text)] = source.source_id
        self._blob = None

    def contains(self, term: str) -> bool:
        key = " ".join(term.lower().split())
        if not key:
            return False
        if self._blob is None:
            self._blob = "\n".join(source.text.lower() for source in self._sources.values())
        return key in self._blob

    def get(self, source_id: str) -> Source | None:
        return self._sources.get(source_id)

    def by_text(self, text: str) -> Source | None:
        source_id = self._by_text.get(self._key(text))
        return self._sources.get(source_id) if source_id else None

    def all(self) -> list[Source]:
        return list(self._sources.values())

    def __len__(self) -> int:
        return len(self._sources)

    def reset(self) -> None:
        self._sources.clear()
        self._by_text.clear()
        self._blob = None


def pmid_of(source_id: str | None) -> str | None:
    if not source_id:
        return None
    if source_id.upper().startswith("PMID:"):
        return source_id.split(":", 1)[1]
    return None


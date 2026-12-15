from __future__ import annotations

from dataclasses import asdict

import re
import time

from .clinical import ClinicalExtractor
from .config import Settings, settings
from .reader import EvidenceItem, ReadResult, build_reader
from .sources import SourceRegistry, pmid_of
from .vector import VectorIndex


class VectorRAG:
    """Dense retrieval baseline with the same text, reader, and prompt as VeriMed."""

    def __init__(
        self,
        vector: VectorIndex,
        extractor: ClinicalExtractor,
        sources: SourceRegistry,
        *,
        cfg: Settings | None = None,
        reader=None,
        allow_demo: bool = True,
    ) -> None:
        self.vector = vector
        self.extractor = extractor
        self.sources = sources
        self.cfg = cfg or settings()
        self.reader = reader or build_reader(self.cfg)
        self.allow_demo = allow_demo

    @property
    def reader_name(self) -> str:
        return getattr(self.reader, "name", type(self.reader).__name__)

    def warm(self) -> None:
        self.vector.search("warm up the clinical retrieval encoder", k=1)

    def answer(self, question: str, *, as_of: str | None = None) -> dict:
        started = time.perf_counter()
        raw_hits = self.vector.search(
            question,
            k=min(len(self.vector.chunks), max(self.cfg.vector_top_k * 4, 8)),
        )
        hits = [
            hit
            for hit in raw_hits
            if self.allow_demo
            or not hit.chunk.source_id.upper().startswith("DEMO:")
        ][: self.cfg.vector_top_k]
        retrieval_ms = round((time.perf_counter() - started) * 1000.0, 2)
        if not hits:
            return self._empty(question, retrieval_ms)

        # The reader needs the study's conclusion, not three question-overlap sentences.
        # Both systems use this exact same evidence policy; VeriMed additionally adds graph paths.
        use_full_abstracts = not str(getattr(self.reader, "name", "")).startswith("rule")
        evidence: list[EvidenceItem] = []
        if use_full_abstracts:
            budget = 2600
            used = 0
            for hit in hits[: self.cfg.vector_top_k]:
                text = hit.chunk.text
                estimate = max(1, len(text) // 4)
                if evidence and used + estimate > budget:
                    break
                from .clinical import split_sentences

                raw_sentences = split_sentences(text) or [text]
                conclusion = " ".join(raw_sentences[-2:])
                evidence.append(
                    EvidenceItem(
                        source_id=hit.chunk.source_id,
                        text=text,
                        quote=conclusion[:900],
                        score=float(hit.score),
                        is_conclusion=True,
                        kind="abstract",
                    )
                )
                used += estimate
        else:
            for hit in hits:
                sentence_rows = self._sentences(question, hit.chunk.text, float(hit.score))
                for sentence, score, is_conclusion in sentence_rows:
                    polarity = self.extractor.polarity(sentence)
                    evidence.append(
                        EvidenceItem(
                            source_id=hit.chunk.source_id,
                            text=sentence,
                            quote=sentence,
                            polarity=polarity.label,
                            polarity_score=polarity.score,
                            uncertainty=polarity.uncertain,
                            score=score,
                            is_conclusion=is_conclusion,
                        )
                    )

            evidence.sort(key=lambda item: (-item.score, item.source_id))
            selected: list[EvidenceItem] = []
            per_source: dict[str, int] = {}
            tokens = 0
            for item in evidence:
                if per_source.get(item.source_id, 0) >= 3:
                    continue
                estimate = max(1, len(item.text) // 4)
                if tokens + estimate > 1000 and selected:
                    break
                selected.append(item)
                tokens += estimate
                per_source[item.source_id] = per_source.get(item.source_id, 0) + 1
            evidence = selected

        if not evidence:
            return self._empty(question, retrieval_ms)
        if use_full_abstracts:
            selected = evidence

        if use_full_abstracts:
            blocks = []
            for item in evidence:
                source = self.sources.get(item.source_id)
                title = source.title if source else ""
                blocks.append(
                    f"[{item.source_id}] TITLE: {title}\nABSTRACT: {item.text}"
                )
            context = "RETRIEVED ABSTRACTS:\n\n" + "\n\n".join(blocks)
        else:
            context = "RETRIEVED PASSAGES:\n" + "\n".join(
                f"[{item.source_id}] {item.text}" for item in evidence
            )

        read_started = time.perf_counter()
        result: ReadResult = self.reader.answer(question, selected, context)
        read_ms = round((time.perf_counter() - read_started) * 1000.0, 2)
        citations = self._citations(result, selected)
        if not citations:
            citations = list(dict.fromkeys(item.source_id for item in selected))
        sources = self._source_payloads(selected, citations)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "status": "BASELINE",
            "verdict": result.verdict,
            "answer": result.explanation,
            "confidence": result.confidence,
            "latency_ms": latency_ms,
            "reader": result.reader,
            "usage": {
                "prompt_tokens": result.usage.prompt_tokens,
                "completion_tokens": result.usage.completion_tokens,
                "total_tokens": result.usage.total_tokens,
                "cost_usd": round(result.usage.cost_usd, 8),
            },
            "backend": self.vector.backend_name,
            "steps": [
                {
                    "name": "Dense vector retrieval",
                    "status": "pass",
                    "detail": f"top {len(hits)} abstracts; encoder {self.vector.backend_name}",
                    "ms": retrieval_ms,
                },
                {
                    "name": "Sentence evidence selection",
                    "status": "pass",
                    "detail": f"{len(selected)} {'abstracts' if use_full_abstracts else 'sentences'} from {len({item.source_id for item in selected})} sources",
                    "ms": 0,
                },
                {
                    "name": "Grounded clinical synthesis",
                    "status": "pass",
                    "detail": f"{result.reader}; {result.usage.total_tokens} tokens",
                    "ms": read_ms,
                },
            ],
            "sources": sources,
            "evidence_debug": [asdict(item) for item in selected],
            "paths": [],
            "graph": None,
            "temporal": {"as_of": as_of, "superseded": [], "note": "Baseline has no temporal graph."},
            "context_preview": context[:1800],
            "retrieved_source_ids": [hit.chunk.source_id for hit in hits],
            "retrieval_scores": [round(float(hit.score), 4) for hit in hits],
        }

    def _sentences(self, question: str, text: str, hit_score: float):
        from .clinical import split_sentences

        sentences = split_sentences(text) or [text]
        rows = []
        for index, sentence in enumerate(sentences):
            overlap = self._overlap(question, sentence)
            is_conclusion = index >= max(0, len(sentences) - 2)
            score = 0.2 + hit_score * 0.65 + 0.08 * min(overlap, 5) + (0.16 if is_conclusion else 0.0)
            rows.append((sentence, score, is_conclusion))
        rows.sort(key=lambda row: -row[1])
        chosen = rows[:2]
        conclusions = [row for row in rows if row[2] and row not in chosen][:1]
        return chosen + conclusions

    @staticmethod
    def _overlap(question: str, sentence: str) -> int:
        q = {token for token in re.findall(r"[a-z0-9]{3,}", question.lower())}
        s = {token for token in re.findall(r"[a-z0-9]{3,}", sentence.lower())}
        return len(q & s)

    def _citations(self, result: ReadResult, selected: list[EvidenceItem]) -> list[str]:
        out: list[str] = []
        for value in result.citations:
            match = re.search(r"PMID[:\s]*(\d+)", value, re.I)
            source_id = f"PMID:{match.group(1)}" if match else value.strip()
            if self.sources.get(source_id) or source_id in {item.source_id for item in selected}:
                out.append(source_id)
        return list(dict.fromkeys(out))

    def _source_payloads(self, selected: list[EvidenceItem], citations: list[str]) -> list[dict]:
        by_id: dict[str, dict] = {}
        for item in selected:
            if item.source_id in by_id:
                continue
            source = self.sources.get(item.source_id)
            by_id[item.source_id] = {
                "source_id": item.source_id,
                "pmid": pmid_of(item.source_id),
                "display_id": source.display_id if source else item.source_id,
                "title": source.title if source else "",
                "quote": item.quote or item.text,
                "snippet": source.snippet(item.quote) if source else item.text[:520],
                "score": round(item.score, 3),
                "demo": bool(source.demo) if source else False,
                "cited": item.source_id in citations,
            }
        return list(by_id.values())

    def _empty(self, question: str, retrieval_ms: float) -> dict:
        return {
            "status": "BASELINE_NO_EVIDENCE",
            "verdict": "maybe",
            "answer": "No passage was retrieved for this question.",
            "confidence": 0.2,
            "latency_ms": retrieval_ms,
            "reader": self.reader_name,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0},
            "backend": self.vector.backend_name,
            "steps": [{"name": "Dense vector retrieval", "status": "warn", "detail": "no hits", "ms": retrieval_ms}],
            "sources": [],
            "paths": [],
            "graph": None,
            "temporal": {"as_of": None, "superseded": [], "note": ""},
            "context_preview": "",
            "retrieved_source_ids": [],
        }


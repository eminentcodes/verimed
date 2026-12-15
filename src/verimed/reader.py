from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field

import httpx

from .config import Settings, settings


SYSTEM_PROMPT = (
    "You are VeriMed, a clinical evidence reader. Answer the question using ONLY the supplied "
    "evidence. Never use outside medical knowledge and never invent a study or a PMID.\n\n"
    "Each evidence block is one complete abstract from the indexed corpus. Abstracts may contain "
    "section labels such as OBJECTIVE, METHODS, RESULTS, and CONCLUSIONS. Decide what the study's "
    "authors concluded, not what one isolated sentence suggests.\n\n"
    "Verdict rubric:\n"
    "- yes: the study's own conclusion supports an affirmative answer to the question.\n"
    "- no: the study's own conclusion supports a negative answer to the question.\n"
    "- maybe: the study is explicitly inconclusive or mixed, or the evidence does not address the question.\n\n"
    "Pay special attention to direction and negation. A finding of 'no significant difference' or "
    "'did not reduce' means no for a question that asks whether the intervention reduces/affects the outcome. "
    "If the question asks whether something happened, follow the authors' final interpretation in the "
    "RESULTS/CONCLUSIONS text and the final paragraph; do not treat a single subgroup result as the conclusion. "
    "A graph path A-[INHIBITS]->E-[METABOLIZED_BY]->B is direct mechanistic evidence that A affects B "
    "through E; if the passages also report increased exposure or effect, answer yes.\n\n"
    "For a which/what-is-recommended question, state the recommendation directly instead of forcing a "
    "yes/no verdict, but still choose the closest verdict.\n\n"
    "Cite the exact source id after every factual sentence, using [PMID 123456] or [DEMO:SOURCE-ID]. "
    "Never cite a source that is not in the evidence. Return only JSON with keys verdict, explanation, "
    "and citations."
)


@dataclass
class EvidenceItem:
    source_id: str
    text: str
    polarity: str = "neutral"
    polarity_score: int = 0
    uncertainty: int = 0
    score: float = 0.0
    is_conclusion: bool = False
    relation: str | None = None
    relation_label: str | None = None
    quote: str | None = None
    kind: str = "passage"

    @property
    def display_text(self) -> str:
        return self.quote or self.text


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class ReadResult:
    verdict: str
    confidence: float
    explanation: str
    citations: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    reader: str = "rule"
    latency_ms: float = 0.0
    raw: dict | None = None
    error: str | None = None


def estimate_tokens(text: str) -> int:
    return max(1, int(math.ceil(len(text) / 4.0)))


def _cost(prompt: int, completion: int, cfg: Settings) -> float:
    return (
        prompt / 1_000_000.0 * cfg.price_input_per_m
        + completion / 1_000_000.0 * cfg.price_output_per_m
    )


def _norm_verdict(value: str) -> str:
    value = (value or "").strip().lower()
    if value.startswith("yes") or value in {"true", "support", "supported"}:
        return "yes"
    if value.startswith("no") or value in {"false", "refute", "refuted"}:
        return "no"
    return "maybe"


class RuleReader:
    """Deterministic reader used for offline reruns; the same reader serves both systems."""

    name = "rule:evidence-polarity-v1"

    def __init__(
        self,
        *,
        positive_weight: float = 1.0,
        negative_weight: float = 1.25,
        uncertainty_weight: float = 0.9,
        threshold: float = 0.8,
        conclusion_boost: float = 0.9,
        cfg: Settings | None = None,
    ) -> None:
        self.positive_weight = positive_weight
        self.negative_weight = negative_weight
        self.uncertainty_weight = uncertainty_weight
        self.threshold = threshold
        self.conclusion_boost = conclusion_boost
        self.cfg = cfg or settings()

    @property
    def params(self) -> dict[str, float]:
        return {
            "positive_weight": self.positive_weight,
            "negative_weight": self.negative_weight,
            "uncertainty_weight": self.uncertainty_weight,
            "threshold": self.threshold,
            "conclusion_boost": self.conclusion_boost,
        }

    def answer(
        self,
        question: str,
        evidence: list[EvidenceItem],
        context: str,
        *,
        graph_path: str | None = None,
    ) -> ReadResult:
        start = time.perf_counter()
        positive = 0.0
        negative = 0.0
        uncertain = 0.0
        ranked: list[tuple[float, EvidenceItem, str]] = []
        seen: set[tuple[str, str]] = set()

        for item in evidence:
            key = (item.source_id, item.display_text.strip().lower())
            if key in seen:
                continue
            seen.add(key)
            weight = max(0.05, min(2.0, item.score or 0.4))
            if item.is_conclusion:
                weight += self.conclusion_boost
            interaction_intent = bool(
                re.search(r"\b(interact|interaction|coadmin|co-admin|concomitant|combination|via)\b", question, re.I)
            )
            if interaction_intent and item.relation in {
                "INHIBITS",
                "METABOLIZED_BY",
                "INTERACTS_WITH",
                "CONTRAINDICATED_WITH",
            }:
                positive += weight * 1.35
                ranked.append((weight + 0.4, item, "positive"))
                continue
            interaction_intent = bool(
                re.search(r"\b(interact|interaction|coadmin|co-admin|concomitant|combination|via)\b", question, re.I)
            )
            if interaction_intent and item.relation in {
                "INHIBITS",
                "METABOLIZED_BY",
                "INTERACTS_WITH",
                "CONTRAINDICATED_WITH",
            }:
                positive += weight * 1.35
                ranked.append((weight + 0.4, item, "positive"))
                continue
            if item.relation == "CONTRAINDICATED_WITH":
                negative += weight * self.negative_weight
                ranked.append((weight, item, "negative"))
                continue
            if item.relation == "TREATS":
                positive += weight * 0.55 * self.positive_weight
            if item.polarity == "positive":
                positive += weight * self.positive_weight
                ranked.append((weight, item, "positive"))
            elif item.polarity == "negative":
                negative += weight * self.negative_weight
                ranked.append((weight, item, "negative"))
            elif item.polarity == "uncertain" or item.uncertainty:
                uncertain += weight * self.uncertainty_weight
                ranked.append((weight, item, "uncertain"))
            else:
                ranked.append((weight * 0.2, item, "neutral"))

        net = positive - negative
        total = positive + negative + uncertain
        if total <= 0:
            verdict = "maybe"
            confidence = 0.35
        elif uncertain > 0.75 * (positive + negative + 0.01) and abs(net) < self.threshold * 1.5:
            verdict = "maybe"
            confidence = 0.45 + min(0.2, uncertain / (total + 1.0))
        elif net >= self.threshold:
            verdict = "yes"
            confidence = 0.55 + min(0.4, abs(net) / (total + 1.0))
        elif net <= -self.threshold:
            verdict = "no"
            confidence = 0.55 + min(0.4, abs(net) / (total + 1.0))
        else:
            verdict = "maybe"
            confidence = 0.42 + min(0.2, (uncertain + 0.5) / (total + 1.0))

        target = {"yes": "positive", "no": "negative", "maybe": "uncertain"}[verdict]
        chosen = [item for _, item, label in sorted(ranked, key=lambda r: -r[0]) if label == target][:3]
        if not chosen:
            chosen = [item for _, item, _ in sorted(ranked, key=lambda r: -r[0])][:2]

        citations: list[str] = []
        for item in chosen:
            if item.source_id not in citations:
                citations.append(item.source_id)
        if graph_path:
            prefix = {
                "yes": "The graph path supports YES.",
                "no": "The graph path supports NO.",
                "maybe": "The graph path is suggestive but not conclusive.",
            }[verdict]
            lead = f"{prefix} Path: {graph_path}."
        else:
            lead = {
                "yes": "The retrieved evidence supports YES.",
                "no": "The retrieved evidence supports NO.",
                "maybe": "The retrieved evidence is mixed or inconclusive.",
            }[verdict]
        if chosen:
            quotes = []
            for item in chosen[:2]:
                text = " ".join(item.display_text.split())
                if len(text) > 260:
                    text = text[:257].rstrip() + "..."
                quotes.append(f'"{text}" [{item.source_id}]')
            explanation = f"{lead} " + " ".join(quotes)
        else:
            explanation = f"{lead} No supporting quote was recovered from the indexed corpus."

        prompt_tokens = estimate_tokens(SYSTEM_PROMPT + "\n" + context + "\n" + question)
        completion_tokens = estimate_tokens(explanation)
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost_usd=_cost(prompt_tokens, completion_tokens, self.cfg),
        )
        return ReadResult(
            verdict=verdict,
            confidence=round(max(0.05, min(0.97, confidence)), 3),
            explanation=explanation,
            citations=citations,
            usage=usage,
            reader=self.name,
            latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
        )


class GroqReader:
    def __init__(
        self,
        cfg: Settings | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        name: str | None = None,
        headers: dict[str, str] | None = None,
        price_input_per_m: float | None = None,
        price_output_per_m: float | None = None,
    ) -> None:
        self.cfg = cfg or settings()
        self.base_url = (base_url or self.cfg.groq_base_url).rstrip("/")
        self.api_key = api_key or self.cfg.groq_api_key
        self.model = model or self.cfg.groq_model
        if not self.api_key:
            raise RuntimeError("LLM API key is not set")
        self.name = name or f"groq:{self.model}"
        self.headers = dict(headers or {})
        self.price_input_per_m = (
            self.cfg.price_input_per_m
            if price_input_per_m is None
            else price_input_per_m
        )
        self.price_output_per_m = (
            self.cfg.price_output_per_m
            if price_output_per_m is None
            else price_output_per_m
        )
        self._fallback = RuleReader(cfg=self.cfg)

    def _parse_json(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("model returned empty content")
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise ValueError("model did not return JSON")

    def answer(
        self,
        question: str,
        evidence: list[EvidenceItem],
        context: str,
        *,
        graph_path: str | None = None,
    ) -> ReadResult:
        start = time.perf_counter()
        user = (
            f"QUESTION: {question}\n\n"
            f"EVIDENCE (complete abstracts from the indexed corpus):\n{context}\n\n"
            "First identify the study's own conclusion. Then answer yes, no, or maybe using only "
            "that evidence. If the question asks about an effect, a reported null result means no. "
            "If the abstract says the findings are inconclusive or calls for further data, use maybe. "
            "Answer with JSON: {\"verdict\":\"yes|no|maybe\",\"explanation\":\"...\","
            "\"citations\":[\"PMID 123456 or DEMO:SOURCE-ID\"]}. "
            "Cite the source after each factual sentence. Do not cite anything not listed above."
        )
        last_error: Exception | None = None
        for attempt in range(3):
            payload = {
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": 700 if attempt == 0 else (600 if attempt == 1 else 500),
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                ],
            }
            if attempt == 0:
                payload["response_format"] = {"type": "json_object"}
            try:
                with httpx.Client(
                    timeout=self.cfg.request_timeout,
                    verify=self.cfg.ca_bundle or True,
                ) as client:
                    response = client.post(
                        f"{self.base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {self.api_key}", **self.headers},
                        json=payload,
                    )
                    response.raise_for_status()
                    body = response.json()
                message = body["choices"][0].get("message") or {}
                parsed = self._parse_json(message.get("content"))
                citations = [str(c) for c in (parsed.get("citations") or [])]
                usage = body.get("usage", {})
                prompt_tokens = int(usage.get("prompt_tokens") or estimate_tokens(user))
                completion_tokens = int(
                    usage.get("completion_tokens")
                    or estimate_tokens(parsed.get("explanation", ""))
                )
                cost = usage.get("cost") or usage.get("total_cost")
                if cost is None:
                    cost = (
                        prompt_tokens / 1_000_000.0 * self.price_input_per_m
                        + completion_tokens / 1_000_000.0 * self.price_output_per_m
                    )
                return ReadResult(
                    verdict=_norm_verdict(str(parsed.get("verdict", "maybe"))),
                    confidence=0.75,
                    explanation=str(parsed.get("explanation") or "").strip(),
                    citations=citations,
                    usage=Usage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=prompt_tokens + completion_tokens,
                        cost_usd=float(cost),
                    ),
                    reader=self.name,
                    latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
                    raw=body,
                )
            except Exception as exc:
                last_error = exc
        fallback = self._fallback.answer(
            question, evidence, context, graph_path=graph_path
        )
        fallback.reader = f"{self.name}->rule"
        fallback.error = f"{type(last_error).__name__}: {last_error}" if last_error else "unknown reader error"
        fallback.latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return fallback


class OpenRouterReader(GroqReader):
    def __init__(self, cfg: Settings | None = None) -> None:
        cfg = cfg or settings()
        if not cfg.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        super().__init__(
            cfg,
            base_url=cfg.openrouter_base_url,
            api_key=cfg.openrouter_api_key,
            model=cfg.openrouter_model,
            name=f"openrouter:{cfg.openrouter_model}",
            headers={
                "HTTP-Referer": "http://localhost:8501",
                "X-Title": "VeriMed",
            },
            price_input_per_m=cfg.openrouter_price_input_per_m,
            price_output_per_m=cfg.openrouter_price_output_per_m,
        )


def build_reader(cfg: Settings | None = None) -> RuleReader | GroqReader:
    cfg = cfg or settings()
    mode = cfg.reader.lower()
    if mode in {"openrouter", "or"}:
        return OpenRouterReader(cfg)
    if mode == "groq":
        return GroqReader(cfg)
    if mode == "llm":
        if cfg.openrouter_api_key:
            return OpenRouterReader(cfg)
        return GroqReader(cfg)
    if mode == "rule":
        return RuleReader(cfg=cfg)
    if cfg.openrouter_api_key:
        return OpenRouterReader(cfg)
    if cfg.groq_api_key:
        return GroqReader(cfg)
    return RuleReader(cfg=cfg)


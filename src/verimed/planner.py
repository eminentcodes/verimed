from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import httpx

from .config import Settings, settings
from .schema import ALL_TYPES, RELATION_TYPES


PLANNER_PROMPT = """You are the query planner for VeriMed, a clinical evidence graph.
Return JSON only. Do not answer the question. Do not invent studies or PMIDs.

Schema:
{
  "intent": "interaction|causal|treatment|comparison|guideline|definition|list|other",
  "question_type": "yes_no|list|explanation",
  "entities": [{"name": "exact term from the question", "type": "Drug|Enzyme|Condition|Biomarker|Outcome|Intervention|Guideline|Concept"}],
  "relations": ["INHIBITS|METABOLIZED_BY|INTERACTS_WITH|TREATS|AFFECTS|ASSOCIATED_WITH|CONTRAINDICATED_WITH|CO_OCCURS_WITH|RECOMMENDS"],
  "decomposition": ["optional sub-question"],
  "notes": "short clarification"
}

Rules:
- Extract only entities the user explicitly names or clearly implies.
- For a causal question, list both the proposed cause and the outcome.
- For a 3+ concept question, list every named concept and the relation that should connect them.
- Use at most 12 entities. If the user asks for a list of hundreds, set intent=list and put the selection rule in notes instead of listing them.
- Never turn a correlation into causation. Use ASSOCIATED_WITH when the text is observational.
"""


VALID_TYPES = set(ALL_TYPES)
VALID_RELATIONS = {item["type"] for item in RELATION_TYPES}
TYPE_ALIASES = {
    "medication": "Drug",
    "medicine": "Drug",
    "pharmacologic": "Drug",
    "gene": "Enzyme",
    "protein": "Enzyme",
    "transporter": "Enzyme",
    "disease": "Condition",
    "syndrome": "Condition",
    "symptom": "Condition",
    "lab": "Biomarker",
    "laboratory": "Biomarker",
    "measure": "Biomarker",
    "endpoint": "Outcome",
    "result": "Outcome",
    "procedure": "Intervention",
    "recommendation": "Guideline",
    "topic": "Concept",
}


def _parse_json(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("planner returned empty content")
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("planner returned no JSON object")
    return json.loads(text[start : end + 1])


def _clean_plan(payload: dict) -> dict:
    intent = str(payload.get("intent", "other")).strip().lower()
    if intent not in {
        "interaction",
        "causal",
        "treatment",
        "comparison",
        "guideline",
        "definition",
        "list",
        "other",
    }:
        intent = "other"
    entities: list[dict] = []
    seen: set[str] = set()
    for item in payload.get("entities", []) or []:
        if isinstance(item, str):
            name, kind = item, "Concept"
        elif isinstance(item, dict):
            name = str(item.get("name", "")).strip()
            kind = str(item.get("type", "Concept")).strip()
        else:
            continue
        name = " ".join(name.split())[:80]
        key = name.casefold()
        if len(name) < 2 or key in seen:
            continue
        seen.add(key)
        kind = TYPE_ALIASES.get(kind.lower(), kind)
        if kind not in VALID_TYPES:
            kind = "Concept"
        entities.append({"name": name, "type": kind})
        if len(entities) >= 12:
            break
    relations: list[str] = []
    for relation in payload.get("relations", []) or []:
        relation = str(relation).strip().upper()
        if relation in VALID_RELATIONS and relation not in relations:
            relations.append(relation)
    decomposition = []
    for step in payload.get("decomposition", []) or []:
        step = " ".join(str(step).split())[:240]
        if step:
            decomposition.append(step)
        if len(decomposition) >= 8:
            break
    return {
        "intent": intent,
        "question_type": str(payload.get("question_type", "yes_no")).strip().lower(),
        "entities": entities,
        "relations": relations,
        "decomposition": decomposition,
        "notes": str(payload.get("notes", ""))[:400],
    }


@dataclass
class Plan:
    intent: str = "other"
    question_type: str = "yes_no"
    entities: list[dict] = field(default_factory=list)
    relations: list[str] = field(default_factory=list)
    decomposition: list[str] = field(default_factory=list)
    notes: str = ""
    planner: str = "rule"
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0

    def as_dict(self) -> dict:
        return {
            "intent": self.intent,
            "question_type": self.question_type,
            "entities": self.entities,
            "relations": self.relations,
            "decomposition": self.decomposition,
            "notes": self.notes,
            "planner": self.planner,
            "error": self.error,
        }


class OpenRouterPlanner:
    def __init__(self, cfg: Settings | None = None, extractor=None) -> None:
        self.cfg = cfg or settings()
        self.extractor = extractor
        self.name = f"openrouter-plan:{self.cfg.openrouter_model}"
        if not self.cfg.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")

    def plan(self, question: str) -> Plan:
        payload = {
            "model": self.cfg.openrouter_model,
            "temperature": 0.0,
            "max_tokens": 800,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": PLANNER_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"QUESTION: {question}\n\n"
                        "Return the plan JSON now. Do not answer the question."
                    ),
                },
            ],
        }
        try:
            with httpx.Client(
                timeout=self.cfg.request_timeout,
                verify=self.cfg.ca_bundle or True,
            ) as client:
                response = client.post(
                    f"{self.cfg.openrouter_base_url.rstrip('/')}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.cfg.openrouter_api_key}",
                        "HTTP-Referer": "http://localhost:8501",
                        "X-Title": "VeriMed",
                    },
                    json=payload,
                )
                response.raise_for_status()
                body = response.json()
            message = body["choices"][0].get("message") or {}
            parsed = _clean_plan(_parse_json(message.get("content")))
            usage = body.get("usage", {}) or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            cost = usage.get("cost") or usage.get("total_cost")
            if cost is None:
                cost = (
                    prompt_tokens / 1_000_000.0 * self.cfg.openrouter_price_input_per_m
                    + completion_tokens / 1_000_000.0 * self.cfg.openrouter_price_output_per_m
                )
            return Plan(
                **parsed,
                planner=self.name,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                cost_usd=float(cost),
            )
        except Exception as exc:
            fallback = RulePlanner(self.extractor).plan(question)
            fallback.error = f"{type(exc).__name__}: {exc}"
            return fallback


class RulePlanner:
    def __init__(self, extractor=None) -> None:
        self.extractor = extractor
        self.name = "rule-plan-v1"

    def plan(self, question: str) -> Plan:
        terms = self.extractor.extract_terms(question) if self.extractor else []
        entities = [
            {"name": term.name, "type": term.type if term.type in VALID_TYPES else "Concept"}
            for term in terms
        ]
        intent = "other"
        if re.search(r"\b(interact|interaction|coadmin|co-admin|concomitant|via)\b", question, re.I):
            intent = "interaction"
        elif re.search(r"\b(cause|causes|caused|lead\s+to|result\s+in|risk\s+factor)\b", question, re.I):
            intent = "causal"
        elif re.search(r"\b(treat|therapy|effective|efficacy|reduce|improve)\b", question, re.I):
            intent = "treatment"
        elif re.search(r"\b(recommend|guideline|should)\b", question, re.I):
            intent = "guideline"
        return Plan(
            intent=intent,
            entities=entities,
            relations=[],
            planner=self.name,
        )


class HybridPlanner:
    """Deterministic planner for ordinary questions, LLM planner for multi-hop ones.

    PubMedQA-style single-abstract questions do not need an extra LLM call; interaction,
    causal, and guideline questions do. This keeps the benchmark cost honest and low while
    preserving the multi-hop planner used by the UI.
    """

    def __init__(self, cfg: Settings, extractor=None) -> None:
        self.rule = RulePlanner(extractor)
        self.llm = None
        if cfg.openrouter_api_key:
            try:
                self.llm = OpenRouterPlanner(cfg, extractor)
            except Exception:
                self.llm = None
        self.name = f"hybrid:{self.llm.name if self.llm else 'rule'}"

    def plan(self, question: str) -> Plan:
        if self.llm is not None and re.search(
            r"\b(interact|interaction|coadmin|co-admin|concomitant|via|"
            r"cause|causes|caused|risk\s+factor|guideline|recommend|should|"
            r"contraindicat|combination|combined)\b",
            question,
            re.I,
        ):
            return self.llm.plan(question)
        return self.rule.plan(question)


def build_planner(cfg: Settings | None = None, extractor=None):
    cfg = cfg or settings()
    mode = cfg.planner.lower()
    if mode in {"off", "none", "rule"}:
        return RulePlanner(extractor)
    if mode in {"openrouter", "llm", "or"}:
        if cfg.openrouter_api_key:
            try:
                return OpenRouterPlanner(cfg, extractor)
            except Exception:
                return RulePlanner(extractor)
        return RulePlanner(extractor)
    if cfg.openrouter_api_key:
        return HybridPlanner(cfg, extractor)
    return RulePlanner(extractor)

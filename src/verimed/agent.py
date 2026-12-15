from __future__ import annotations

import asyncio
import re
import time
from dataclasses import asdict, dataclass

from .clinical import ClinicalExtractor, EntityTerm
from .config import Settings, settings
from .planner import build_planner
from .reader import EvidenceItem, ReadResult, RuleReader, build_reader
from .sources import Source, SourceRegistry, pmid_of
from .vector import VectorIndex


def _stem_token(token: str) -> str:
    token = token.lower()
    for suffix in ("ation", "ition", "tion", "ment", "ness", "ing", "ant", "ent", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 5:
            return token[: -len(suffix)]
    return token


def _same_entity(entity, term) -> bool:
    name = (getattr(entity, "name", "") or "").lower()
    if not name:
        return False
    if name == term.canonical:
        return True
    name_tokens = {
        _stem_token(token) for token in re.findall(r"[a-z0-9]{3,}", name)
        if token not in {"the", "and", "with", "for", "from"}
    }
    term_tokens = {
        _stem_token(token) for token in re.findall(r"[a-z0-9]{3,}", term.canonical)
        if token not in {"the", "and", "with", "for", "from"}
    }
    if term_tokens and name_tokens:
        matched = 0
        for left in term_tokens:
            for right in name_tokens:
                if left == right or (
                    min(len(left), len(right)) >= 6
                    and (left.startswith(right) or right.startswith(left))
                ):
                    matched += 1
                    break
        if matched >= max(1, (len(term_tokens) + 1) // 2):
            return True
    if term.type == "Concept":
        return term.canonical in name or name in term.canonical
    return term.canonical in name or name in term.canonical


def _clip(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3].rstrip() + "..."


CAUSAL_RE = re.compile(
    r"\b(cause|causes|caused|causing|lead\s+to|leads\s+to|led\s+to|result\s+in|"
    r"results\s+in|risk\s+factor|increase\s+risk|increases?\s+risk|"
    r"raise\s+risk|raises?\s+risk|reduce\s+risk|reduces?\s+risk)\b",
    re.I,
)

CITATION_RE = re.compile(r"\[(?:PMID[:\s]*(\d{5,9})|(DEMO:[^\]]+))\]", re.I)


@dataclass
class Seed:
    id: str
    name: str
    type: str


@dataclass
class GraphSlice:
    entities: list
    relations: list


class VeriMedAgent:
    def __init__(
        self,
        graph,
        extractor: ClinicalExtractor,
        sources: SourceRegistry,
        vector: VectorIndex,
        *,
        cfg: Settings | None = None,
        reader=None,
        planner=None,
        allow_demo: bool = True,
    ) -> None:
        self.graph = graph
        self.extractor = extractor
        self.sources = sources
        self.vector = vector
        self.cfg = cfg or settings()
        self.reader = reader or build_reader(self.cfg)
        self.planner = planner or build_planner(self.cfg, extractor)
        self.allow_demo = allow_demo

    def _source_allowed(self, source_id: str | None) -> bool:
        if self.allow_demo or not source_id:
            return True
        return not str(source_id).upper().startswith("DEMO:")

    @property
    def reader_name(self) -> str:
        return getattr(self.reader, "name", type(self.reader).__name__)

    @property
    def planner_name(self) -> str:
        return getattr(self.planner, "name", type(self.planner).__name__) if self.planner else "none"

    async def resolve_seeds(
        self,
        question: str,
        as_of: str | None = None,
        terms: list[EntityTerm] | None = None,
    ) -> tuple[list[Seed], list[str], dict]:
        terms = terms if terms is not None else self.extractor.extract_terms(question)
        seeds: dict[str, Seed] = {}
        missing: list[str] = []
        debug = {"terms": [t.name for t in terms], "resolved": [], "missing": []}
        clinical = [
            term
            for term in terms
            if term.type in {"Drug", "Enzyme", "Condition", "Biomarker", "Intervention"}
            and len(term.name.strip()) >= 4
        ]
        for term in (clinical or terms)[:6]:
            matched = None
            for variant in self._term_variants(term.name):
                result = await self.graph.search(
                    variant, kinds=["entity"], k=5, as_of=as_of
                )
                for hit in result.hits:
                    entity = getattr(hit, "entity", None)
                    if entity is not None and _same_entity(entity, term):
                        matched = entity
                        break
                if matched is not None:
                    break
            if matched is None:
                missing.append(term.name)
                continue
            seeds[matched.id] = Seed(id=matched.id, name=matched.name, type=matched.type)
            debug["resolved"].append({"term": term.name, "id": matched.id, "name": matched.name})

        if len(seeds) < 2:
            result = await self.graph.search(question, kinds=["entity"], k=10, as_of=as_of)
            for hit in result.hits:
                entity = getattr(hit, "entity", None)
                if entity is not None and self._fallback_entity_ok(entity, question):
                    seeds.setdefault(entity.id, Seed(id=entity.id, name=entity.name, type=entity.type))
        debug["missing"] = missing
        return list(seeds.values())[:12], missing, debug

    @staticmethod
    def _needs_graph(question: str, terms, plan) -> bool:
        """Only pay for graph traversal when the question is multi-hop or names a
        drug/enzyme. Single-abstract PubMedQA questions use the fast dense path.
        """
        if plan is not None and plan.intent in {"interaction", "causal"}:
            return True
        if re.search(
            r"\b(interact|interaction|coadmin|co-admin|concomitant|contraindicat|"
            r"cause|causes|caused|risk\s+factor)\b",
            question,
            re.I,
        ):
            return True
        return any(
            term.type in {"Drug", "Enzyme"} and len(term.name.strip()) >= 4
            for term in terms
        )

    @staticmethod
    def _term_variants(name: str) -> list[str]:
        generic = {
            "outcome", "outcomes", "risk", "risks", "level", "levels", "value",
            "values", "event", "events", "marker", "markers", "patient", "patients",
            "adult", "adults", "treatment", "therapy", "effect", "effects",
        }
        tokens = [
            token for token in re.findall(r"[A-Za-z0-9-]{3,}", name)
            if token.lower() not in generic
        ]
        variants = [name]
        if tokens:
            phrase = " ".join(tokens)
            if phrase and phrase.lower() != name.lower():
                variants.append(phrase)
        for token in tokens:
            variants.append(token)
            lowered = token.lower()
            if lowered.endswith("ant") and len(token) > 6:
                variants.append(token[:-3] + "ation")
            if lowered.endswith("ent") and len(token) > 6:
                variants.append(token[:-3] + "ence")
            if lowered.endswith("s") and len(token) > 4:
                variants.append(token[:-1])
            elif len(token) > 4:
                variants.append(token + "s")
        ordered: list[str] = []
        seen: set[str] = set()
        for variant in variants:
            key = variant.strip().lower()
            if len(key) >= 3 and key not in seen:
                seen.add(key)
                ordered.append(variant.strip())
        return ordered[:6]

    async def answer(self, question: str, *, as_of: str | None = None) -> dict:
        started = time.perf_counter()
        terms = self.extractor.extract_terms(question)
        plan = None
        if self.planner is not None:
            plan = await asyncio.to_thread(self.planner.plan, question)
            existing = {term.canonical for term in terms}
            for entity in plan.entities:
                name = str(entity.get("name", "")).strip()
                canonical = name.casefold()
                if not name or canonical in existing:
                    continue
                if not self._planner_entity_explicit(name, question):
                    continue
                existing.add(canonical)
                terms.append(
                    EntityTerm(
                        type=entity["type"],
                        name=name,
                        canonical=canonical,
                        id=f"plan:{canonical}",
                    )
                )
        causal_intent = bool(
            CAUSAL_RE.search(question) or (plan is not None and plan.intent == "causal")
        )
        if causal_intent:
            absent_drugs = [
                term.name
                for term in terms
                if term.type == "Drug"
                and len(term.name.strip()) >= 3
                and not any(
                    self.sources.contains(variant)
                    for variant in self._term_variants(term.name)
                )
            ]
            if absent_drugs:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                return self._refusal(
                    question,
                    terms,
                    [term.name for term in terms if term.name in absent_drugs],
                    f"{', '.join(absent_drugs[:3])} does not appear in the indexed corpus",
                    latency_ms=latency_ms,
                    gate=None,
                    gate_ms=0.0,
                    seed_debug={"terms": [term.name for term in terms], "resolved": [], "missing": absent_drugs},
                    as_of=as_of,
                    plan=plan,
                )

        graph_needed = self._needs_graph(question, terms, plan)
        if graph_needed:
            seeds, missing, seed_debug = await self.resolve_seeds(
                question, as_of=as_of, terms=terms
            )
        else:
            seeds, missing = [], []
            seed_debug = {
                "terms": [term.name for term in terms],
                "resolved": [],
                "missing": [],
                "skipped": "single-hop question; dense evidence only",
            }
        seed_ids = [seed.id for seed in seeds]
        seed_debug["planner"] = self.planner_name

        gate_started = time.perf_counter()
        gate = None
        gate_error = None
        if graph_needed and terms:
            try:
                gate = await self.graph.check_answerable(
                    question, terms=[term.name for term in terms[:8]], as_of=as_of
                )
            except Exception as exc:
                gate_error = f"{type(exc).__name__}: {exc}"
        gate_ms = round((time.perf_counter() - gate_started) * 1000.0, 2)

        graph_started = time.perf_counter()
        graph_slice = GraphSlice(entities=[], relations=[])
        if graph_needed and seed_ids:
            try:
                graph_slice = await self._neighbor_slice(seed_ids, as_of=as_of)
            except Exception as exc:
                gate_error = (gate_error + "; " if gate_error else "") + f"neighbors: {exc}"
        graph_ms = round((time.perf_counter() - graph_started) * 1000.0, 2)

        search_started = time.perf_counter()
        passage_hits = []
        if graph_needed:
            try:
                passage_result = await self.graph.search(
                    question, kinds=["passage"], k=8, as_of=as_of
                )
                passage_hits = passage_result.hits
            except Exception:
                passage_hits = []
        search_ms = round((time.perf_counter() - search_started) * 1000.0, 2)

        # Shared semantic seed retrieval. Both systems use the same dense index and top-k;
        # VeriMed's extra value is the graph expansion and relation/path evidence below.
        vector_hits = []
        try:
            vector_hits = [
                hit
                for hit in self.vector.search(
                    question, k=max(self.cfg.vector_top_k * 2, 6)
                )
                if self._source_allowed(hit.chunk.source_id)
            ]
        except Exception:
            vector_hits = []

        evidence, entity_map, relation_edges = self._build_evidence(
            question,
            seeds,
            graph_slice,
            passage_hits,
            vector_hits,
            graph_needed=graph_needed,
            as_of=as_of,
        )
        if not evidence:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            reason = ", ".join(missing[:5]) if missing else "no supporting passage"
            return self._refusal(
                question,
                terms,
                missing,
                reason,
                latency_ms=latency_ms,
                gate=gate,
                gate_ms=gate_ms,
                seed_debug=seed_debug,
                as_of=as_of,
                plan=plan,
            )

        context, selected = self._context(evidence, entity_map)
        paths = (
            await self._paths_async(
                seeds, question=question, as_of=as_of, plan=plan
            )
            if graph_needed and seed_ids
            else []
        )
        if causal_intent and not (
            self._causal_passage_support(question, terms, selected)
            or self._path_supports_claim(question, paths)
        ):
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            resolved = ", ".join(seed.name for seed in seeds[:4]) or ", ".join(
                term.name for term in terms[:4]
            )
            return self._refusal(
                question,
                terms,
                missing,
                (
                    "no causal or association path connects "
                    f"{resolved or 'the named concepts'} in the indexed corpus"
                ),
                latency_ms=latency_ms,
                gate=gate,
                gate_ms=gate_ms,
                seed_debug=seed_debug,
                as_of=as_of,
                plan=plan,
            )
        proof = self._assemble_proof(seeds, entity_map, relation_edges, paths)
        graph_path = proof["paths"][0]["text"] if proof["paths"] else None
        read_started = time.perf_counter()
        result: ReadResult = self.reader.answer(
            question, selected, context, graph_path=graph_path
        )
        read_ms = round((time.perf_counter() - read_started) * 1000.0, 2)

        citations = self._citations(result, selected)
        if not citations:
            citations = list(dict.fromkeys(item.source_id for item in selected))
        sources = self._source_payloads(selected, citations)
        graph_payload = self._merge_graph(proof["graph"], selected, entity_map, citations)

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        answer = self._grounded_answer(result.explanation, selected, citations)
        if result.error:
            answer += f" (reader fallback: {result.error})"
        interaction_intent = bool(
            re.search(
                r"\b(interact|interaction|coadmin|co-admin|concomitant|combination|via)\b",
                question,
                re.I,
            )
        ) or bool(plan is not None and plan.intent == "interaction")
        if (
            interaction_intent
            and proof["paths"]
            and self._path_supports_claim(question, proof["paths"])
        ):
            result_verdict = "yes"
        else:
            result_verdict = result.verdict
        if result_verdict == "yes" and result.verdict != "yes":
            answer = re.sub(
                r"(The graph path supports )\w+\.", r"\1YES.", answer, count=1
            )
        plan_intent = plan.intent if plan is not None else "other"
        question_type = plan.question_type if plan is not None else "yes_no"
        verdict_display = result_verdict
        if question_type in {"list", "explanation"} or plan_intent == "guideline":
            verdict_display = "guidance"
        return {
            "status": "VERIFIED",
            "verdict": result_verdict,
            "verdict_display": verdict_display,
            "answer_type": question_type,
            "answer": answer,
            "confidence": result.confidence,
            "latency_ms": latency_ms,
            "reader": result.reader,
            "reader_error": result.error,
            "usage": {
                "prompt_tokens": result.usage.prompt_tokens
                + (plan.prompt_tokens if plan is not None else 0),
                "completion_tokens": result.usage.completion_tokens
                + (plan.completion_tokens if plan is not None else 0),
                "total_tokens": result.usage.total_tokens
                + (plan.total_tokens if plan is not None else 0),
                "reader_tokens": result.usage.total_tokens,
                "planner_tokens": plan.total_tokens if plan is not None else 0,
                "cost_usd": round(
                    result.usage.cost_usd
                    + (plan.cost_usd if plan is not None else 0.0),
                    8,
                ),
            },
            "backend": type(getattr(self.graph, "store", None)).__name__,
            "steps": [
                {
                    "name": "Ontology & coverage gate",
                    "status": "pass" if (gate is None or str(getattr(gate, "verdict", "")) != "missing") else "warn",
                    "detail": (
                        f"terms: {', '.join(seed_debug['terms'][:6]) or 'none'}; "
                        f"missing: {', '.join(missing[:4]) or 'none'}"
                    ),
                    "ms": gate_ms,
                },
                {
                    "name": "HydraDB multi-hop traversal",
                    "status": "pass" if graph_slice.relations else "warn",
                    "detail": (
                        f"{len(entity_map)} graph entities, "
                        f"{sum(1 for item in evidence if item.relation)} relation evidence, "
                        f"{len(graph_slice.relations)} traversed relations"
                    ),
                    "ms": round(graph_ms + search_ms, 2),
                },
                {
                    "name": "Grounded clinical synthesis",
                    "status": "pass",
                    "detail": f"{result.reader}; {result.usage.total_tokens} tokens",
                    "ms": read_ms,
                },
            ],
            "sources": sources,
            "citations": citations,
            "evidence_debug": [asdict(item) for item in selected],
            "retrieved_source_ids": list(dict.fromkeys(item.source_id for item in selected)),
            "paths": proof["paths"],
            "graph": graph_payload,
            "temporal": {
                "as_of": as_of,
                "superseded": self._superseded(graph_slice),
                "note": "PubMedQA abstracts are undated; live notes carry event_time for temporal replay.",
            },
            "context_preview": context[:1800],
            "seed_debug": seed_debug,
            "plan": plan.as_dict() if plan is not None else {},
        }

    def _build_evidence(
        self,
        question,
        seeds,
        graph_slice,
        passage_hits,
        vector_hits,
        *,
        graph_needed: bool = False,
        as_of=None,
    ):
        entity_map = {seed.id: seed.name for seed in seeds}
        if graph_slice is not None:
            for entity in graph_slice.entities:
                entity_map.setdefault(entity.id, entity.name)
        evidence: list[EvidenceItem] = []
        relation_edges: list[dict] = []
        relation_priority = {
            "INHIBITS": 0,
            "METABOLIZED_BY": 1,
            "INTERACTS_WITH": 2,
            "CONTRAINDICATED_WITH": 3,
            "TREATS": 4,
            "AFFECTS": 5,
            "ASSOCIATED_WITH": 6,
            "CO_OCCURS_WITH": 9,
        }
        relation_evidence_index: dict[tuple[str, str], int] = {}
        use_full_abstracts = not str(self.reader_name).startswith("rule")

        source_ids: set[str] = set()
        if graph_slice is not None:
            for relation in graph_slice.relations:
                props = dict(relation.properties or {})
                source_id = props.get("source_id")
                quote = props.get("evidence") or ""
                if not source_id and quote:
                    source = self.sources.by_text(quote)
                    source_id = source.source_id if source else None
                if not source_id or not self._source_allowed(source_id):
                    continue
                name_from = entity_map.get(relation.from_entity, relation.from_entity)
                name_to = entity_map.get(relation.to_entity, relation.to_entity)
                connected = (
                    relation.from_entity in entity_map
                    and relation.to_entity in entity_map
                )
                # Hub co-occurrence edges are noise unless both ends are real seeds.
                if relation.type == "CO_OCCURS_WITH" and not connected:
                    continue
                source_ids.add(source_id)
                label = f"{name_from} -[{relation.type}]-> {name_to}"
                domain_relation = relation.type not in {"CO_OCCURS_WITH", "ASSOCIATED_WITH"}
                score = (1.0 if domain_relation else 0.58) + (0.1 if connected else 0.0)
                if props.get("is_conclusion"):
                    score += 0.15
                item = EvidenceItem(
                    source_id=source_id,
                    text=quote or label,
                    quote=quote or None,
                    polarity=str(props.get("polarity", "neutral")),
                    polarity_score=int(props.get("polarity_score", 0) or 0),
                    uncertainty=int(props.get("uncertainty", 0) or 0),
                    score=score,
                    is_conclusion=bool(props.get("is_conclusion")),
                    relation=relation.type,
                    relation_label=label,
                    kind="relation",
                )
                key = (source_id, (quote or label).strip().lower())
                existing_index = relation_evidence_index.get(key)
                if existing_index is None:
                    relation_evidence_index[key] = len(evidence)
                    evidence.append(item)
                else:
                    existing = evidence[existing_index]
                    if relation_priority.get(item.relation, 9) < relation_priority.get(
                        existing.relation, 9
                    ):
                        evidence[existing_index] = item
                relation_edges.append(
                    {
                        "id": relation.id,
                        "source": relation.from_entity,
                        "target": relation.to_entity,
                        "label": relation.type,
                        "kind": "relation",
                        "quote": quote,
                        "source_id": source_id,
                        "polarity": props.get("polarity", "neutral"),
                        "is_current": relation.is_current,
                    }
                )

        seen_abstracts: set[str] = set()

        def add_abstract(source_id: str, score: float) -> None:
            if source_id in seen_abstracts or not self._source_allowed(source_id):
                return
            source = self.sources.get(source_id)
            if source is None or not source.text.strip():
                return
            from .clinical import split_sentences

            sentences = split_sentences(source.text) or [source.text]
            conclusion = " ".join(sentences[-2:])
            evidence.append(
                EvidenceItem(
                    source_id=source_id,
                    text=source.text,
                    quote=conclusion[:900],
                    score=score,
                    is_conclusion=True,
                    kind="abstract",
                )
            )
            seen_abstracts.add(source_id)

        if use_full_abstracts:
            # Same dense top-k as the vector baseline. The graph system must not win by
            # hiding the baseline's retrieval, and graph lexical scores must not outrank
            # the dense abstracts. Relations are added separately as supplementary proof.
            for hit in (vector_hits or [])[: self.cfg.vector_top_k]:
                add_abstract(hit.chunk.source_id, 2.0 + float(hit.score))
            if not seen_abstracts:
                for source_id in list(source_ids)[:4]:
                    add_abstract(source_id, 1.0)
                for hit in passage_hits or []:
                    passage = getattr(hit, "passage", None)
                    if passage is not None:
                        add_abstract(passage.source_id, 0.9)
        else:
            # Deterministic reader: sentence-level polarity evidence.
            from .clinical import split_sentences

            def add_sentences(source_id: str, text: str, base: float) -> None:
                if not self._source_allowed(source_id):
                    return
                sentences = split_sentences(text) or [text]
                rows = []
                for index, sentence in enumerate(sentences):
                    overlap = self._overlap(question, sentence)
                    is_conclusion = index >= max(0, len(sentences) - 2)
                    score = base + 0.08 * min(overlap, 5) + (0.16 if is_conclusion else 0.0)
                    rows.append((sentence, score, is_conclusion))
                rows.sort(key=lambda row: -row[1])
                chosen = rows[:2]
                conclusions = [row for row in rows if row[2] and row not in chosen][:1]
                for sentence, score, is_conclusion in chosen + conclusions:
                    polarity = self.extractor.polarity(sentence)
                    evidence.append(
                        EvidenceItem(
                            source_id=source_id,
                            text=sentence,
                            quote=sentence,
                            polarity=polarity.label,
                            polarity_score=polarity.score,
                            uncertainty=polarity.uncertain,
                            score=score,
                            is_conclusion=is_conclusion,
                        )
                    )

            for hit in (vector_hits or [])[: self.cfg.vector_top_k]:
                add_sentences(hit.chunk.source_id, hit.chunk.text, 0.2 + 0.65 * float(hit.score))
        evidence.sort(key=lambda item: (-item.score, item.source_id))

        context_relation_intent = bool(
            re.search(
                r"\b(interact|interaction|coadmin|co-admin|concomitant|combination|via|"
                r"contraindicat|cause|causes|caused|risk\s+factor)\b",
                question,
                re.I,
            )
        )
        relation_items = sorted(
            [item for item in evidence if item.relation],
            key=lambda item: (
                relation_priority.get(item.relation or "", 9),
                -item.score,
            ),
        )[: (6 if context_relation_intent else 0)]
        abstract_items = [item for item in evidence if item.kind == "abstract"][:4]
        other_items = [
            item for item in evidence if not item.relation and item.kind != "abstract"
        ]
        is_rule = str(getattr(self.reader, "name", "")).startswith("rule")
        # The complete abstract is the answer evidence. Graph paths are supplementary
        # and must never push the source abstract out of the reader's context budget.
        # The deterministic reader sees exactly the dense abstract sentences, the same
        # evidence the vector baseline sees; graph paths are reported separately as proof.
        ordered = other_items if is_rule else abstract_items + relation_items + other_items

        selected: list[EvidenceItem] = []
        per_source: dict[str, int] = {}
        tokens = 0
        max_tokens = 1200 if is_rule else 2700
        max_items = 18 if is_rule else 14
        for item in ordered:
            limit = 1 if item.kind == "abstract" else (3 if not item.relation else 2)
            if per_source.get(item.source_id, 0) >= limit:
                continue
            estimate = max(1, len(item.display_text) // 4)
            if tokens + estimate > max_tokens and selected:
                break
            selected.append(item)
            tokens += estimate
            per_source[item.source_id] = per_source.get(item.source_id, 0) + 1
            if len(selected) >= max_items:
                break

        return selected, entity_map, relation_edges

    async def _paths_async(self, seeds, *, question: str = "", as_of=None, plan=None):
        interaction_intent = bool(
            re.search(r"\b(interact|interaction|coadmin|co-admin|concomitant|combination|via)\b", question, re.I)
        ) or bool(plan is not None and plan.intent == "interaction")
        causal_intent = bool(CAUSAL_RE.search(question)) or bool(
            plan is not None and plan.intent == "causal"
        )
        base_mechanism = ["INHIBITS", "METABOLIZED_BY", "CONTRAINDICATED_WITH"]
        mechanism_types = list(base_mechanism)
        domain_types = mechanism_types + ["TREATS", "AFFECTS"]
        if plan is not None and plan.relations:
            domain_types = list(dict.fromkeys(plan.relations + domain_types))
        if causal_intent:
            domain_types = domain_types + ["ASSOCIATED_WITH"]
        paths = []
        for index, first in enumerate(seeds):
            for second in seeds[index + 1 :]:
                try:
                    result = await self.graph.find_path(
                        first.id,
                        second.id,
                        max_depth=3,
                        types=mechanism_types if interaction_intent else domain_types,
                        as_of=as_of,
                    )
                except Exception:
                    continue
                if not result.found and interaction_intent:
                    try:
                        result = await self.graph.find_path(
                            first.id, second.id, max_depth=3, types=domain_types, as_of=as_of
                        )
                    except Exception:
                        continue
                if not result.found:
                    continue
                edges = []
                nodes = [first.id]
                text_parts = [first.name]
                for step in result.steps:
                    relation = step.relation
                    edge_id = relation.id
                    edges.append(
                        {
                            "id": edge_id,
                            "source": relation.from_entity,
                            "target": relation.to_entity,
                            "label": relation.type,
                            "kind": "relation",
                            "quote": (relation.properties or {}).get("evidence", ""),
                            "source_id": (relation.properties or {}).get("source_id"),
                            "polarity": (relation.properties or {}).get("polarity", "neutral"),
                        }
                    )
                    nodes.append(step.entity.id)
                    text_parts.append(f"-[{relation.type}]-> {step.entity.name}")
                if any(
                    not self._source_allowed(edge.get("source_id"))
                    for edge in edges
                ):
                    continue
                paths.append(
                    {
                        "start": first.id,
                        "end": second.id,
                        "nodes": nodes,
                        "edges": [edge["id"] for edge in edges],
                        "edge_data": edges,
                        "text": " ".join(text_parts),
                    }
                )
                if len(paths) >= 3:
                    break
        paths.sort(
            key=lambda item: (
                -sum(1 for edge in item["edge_data"] if edge["label"] != "CO_OCCURS_WITH"),
                -len(item["edges"]),
            )
        )
        return paths[:3]

    def _assemble_proof(self, seeds, entity_map, relation_edges, paths):
        nodes = [
            {"id": seed.id, "label": seed.name, "type": seed.type, "seed": True, "kind": "entity"}
            for seed in seeds
        ]
        seen = {node["id"] for node in nodes}
        edges = list(relation_edges)
        edge_ids = {edge["id"] for edge in edges}
        for path in paths:
            for edge in path.get("edge_data", []):
                if edge["id"] not in edge_ids:
                    edges.append(edge)
                    edge_ids.add(edge["id"])
        for edge in edges:
            if edge["source"] not in seen:
                nodes.append(
                    {
                        "id": edge["source"],
                        "label": entity_map.get(edge["source"], edge["source"]),
                        "type": "Concept",
                        "seed": False,
                        "kind": "entity",
                    }
                )
                seen.add(edge["source"])
            if edge["target"] not in seen:
                nodes.append(
                    {
                        "id": edge["target"],
                        "label": entity_map.get(edge["target"], edge["target"]),
                        "type": "Concept",
                        "seed": False,
                        "kind": "entity",
                    }
                )
                seen.add(edge["target"])
        graph = {
            "nodes": nodes,
            "edges": edges,
        }
        if paths:
            payload_paths = [
                {
                    "start": path["start"],
                    "end": path["end"],
                    "nodes": path["nodes"],
                    "edges": path["edges"],
                    "text": path["text"],
                }
                for path in paths
            ]
        elif seeds and edges:
            payload_paths = [
                {
                    "start": seeds[0].id,
                    "end": seeds[-1].id,
                    "nodes": [node["id"] for node in nodes],
                    "edges": [edge["id"] for edge in edges],
                    "text": " | ".join(
                        f"{entity_map.get(edge['source'], edge['source'])} -[{edge['label']}]-> {entity_map.get(edge['target'], edge['target'])}"
                        for edge in edges[:4]
                    ),
                }
            ]
        else:
            payload_paths = []
        return {"paths": payload_paths, "graph": graph}

    def _context(self, evidence: list[EvidenceItem], entity_map: dict[str, str]):
        selected: list[EvidenceItem] = []
        parts: list[str] = []
        tokens = 0
        budget = 2700

        def append(line: str, item: EvidenceItem) -> bool:
            nonlocal tokens
            estimate = max(1, len(line) // 4)
            if tokens + estimate > budget and selected:
                return False
            selected.append(item)
            parts.append(line)
            tokens += estimate
            return True

        abstracts = [item for item in evidence if item.kind == "abstract"][:4]
        relations = [item for item in evidence if item.relation][:6]
        snippets = [
            item for item in evidence if not item.relation and item.kind != "abstract"
        ][:16]

        if abstracts:
            parts.append("COMPLETE ABSTRACTS:")
            for item in abstracts:
                source = self.sources.get(item.source_id)
                title = source.title if source else ""
                line = (
                    f"[{item.source_id}] TITLE: {title}\n"
                    f"ABSTRACT: {item.text}"
                )
                if not append(line, item):
                    break

        if relations:
            parts.append("GRAPH PATHS AND RELATION EVIDENCE:")
            for item in relations:
                quote = (item.quote or item.text or "").strip()
                line = f"PATH {item.relation_label} | [{item.source_id}] {quote}"
                if not append(line, item):
                    break

        if not abstracts and snippets:
            parts.append("SOURCE PASSAGES:")
            for item in snippets:
                line = f"[{item.source_id}] {item.display_text}"
                if not append(line, item):
                    break

        return "VERIFIED EVIDENCE:\n\n" + "\n\n".join(parts), selected

    def _causal_passage_support(
        self, question: str, terms, selected: list[EvidenceItem]
    ) -> bool:
        """A causal claim is answerable only when the proposed cause and the outcome
        occur in the same retrieved abstract (or, for the deterministic reader, the same
        source evidence block). Questions about drugs absent from the corpus are refused.
        """
        texts = [
            item.text.lower()
            for item in selected
            if item.kind == "abstract" and item.text
        ]
        if not texts:
            texts = [item.text.lower() for item in selected if item.text]
        if not texts:
            return False

        def present(term: str, text: str) -> bool:
            term = term.lower().strip()
            if not term:
                return False
            if term in text:
                return True
            tokens = [token for token in re.findall(r"[a-z0-9'-]{4,}", term)]
            if not tokens:
                return False
            text_tokens = set(re.findall(r"[a-z0-9'-]{4,}", text))
            return all(token in text_tokens for token in tokens)

        drug_terms = [
            term.name
            for term in terms
            if term.type in {"Drug", "Enzyme"} and len(term.name.strip()) >= 3
        ]
        outcome_terms = [
            term.name
            for term in terms
            if term.type in {"Condition", "Outcome", "Biomarker"}
            and len(term.name.strip()) >= 3
        ]

        if drug_terms:
            # The named drug must actually appear, and one of its outcomes must appear
            # in the same evidence block. A graph path or snippet about HIV alone cannot
            # justify "zorblaximab causes HIV".
            for drug in drug_terms:
                blocks = [text for text in texts if present(drug, text)]
                if not blocks:
                    continue
                for outcome in outcome_terms:
                    if any(present(outcome, text) for text in blocks):
                        return True
            return False

        match = re.search(
            r"(?:does|do|can|could|is|are)\s+(.+?)\s+"
            r"(?:cause|causes|caused|impair|impairs|lead\s+to|result\s+in|"
            r"increase|increases|decrease|decreases|reduce|reduces)\s+(.+?)\??$",
            question,
            re.I,
        )
        if not match:
            return False
        subject = match.group(1).strip().lower()
        outcome = match.group(2).strip().lower()
        return any(present(subject, text) and present(outcome, text) for text in texts)

    @staticmethod
    def _path_supports_claim(question: str, paths) -> bool:
        if not paths:
            return False
        terms = {
            token
            for token in re.findall(r"[a-z0-9]{5,}", question.lower())
            if token
            not in {
                "does", "which", "there", "about", "these", "their", "after",
                "before", "cause", "causes", "caused", "increase", "increases",
                "decrease", "decreases", "impair", "impairs", "reduce", "reduces",
                "interact", "interaction", "coadmin", "concomitant", "combination",
                "patients", "patient", "therapy", "treatment",
            }
        }
        for path in paths:
            text = str(path.get("text", "")).lower()
            if sum(1 for term in terms if term in text) >= 2:
                return True
        match = re.search(
            r"(?:does|do|can|could|is|are)\s+(.+?)\s+"
            r"(?:cause|causes|caused|impair|impairs|lead\s+to|result\s+in|"
            r"increase|increases|decrease|decreases|reduce|reduces)\s+(.+?)\??$",
            question,
            re.I,
        )
        if not match:
            return False
        subject = match.group(1).strip().lower()
        outcome = match.group(2).strip().lower()
        for path in paths:
            text = str(path.get("text", "")).lower()
            if subject in text and outcome in text:
                return True
        return False

    def _citations(self, result: ReadResult, selected: list[EvidenceItem]) -> list[str]:
        out: list[str] = []
        for value in result.citations:
            match = re.search(r"PMID[:\s]*(\d+)", value, re.I)
            if match:
                source_id = f"PMID:{match.group(1)}"
            else:
                source_id = value.strip()
            if self.sources.get(source_id) or source_id in {item.source_id for item in selected}:
                out.append(source_id)
        return list(dict.fromkeys(out))

    def _grounded_answer(
        self, answer: str, selected: list[EvidenceItem], citations: list[str]
    ) -> str:
        valid = {item.source_id for item in selected}
        present: set[str] = set()

        def replace(match: re.Match) -> str:
            digits, demo = match.group(1), match.group(2)
            source_id = f"PMID:{digits}" if digits else (demo or "").strip()
            if source_id not in valid:
                return ""
            present.add(source_id)
            source = self.sources.get(source_id)
            label = source.display_id if source else (
                f"PMID {digits}" if digits else source_id
            )
            return f"[{label}]"

        cleaned = CITATION_RE.sub(replace, answer or "")
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        missing = [source_id for source_id in citations if source_id not in present]
        if missing:
            labels = []
            for source_id in missing[:4]:
                source = self.sources.get(source_id)
                labels.append(f"[{source.display_id if source else source_id}]")
            cleaned = cleaned.rstrip() + "\n\nSources: " + ", ".join(labels)
        return cleaned

    def _source_payloads(self, selected: list[EvidenceItem], citations: list[str]) -> list[dict]:
        by_id: dict[str, dict] = {}
        for item in selected:
            if item.source_id in by_id:
                if item.quote and item.quote not in by_id[item.source_id]["quotes"]:
                    by_id[item.source_id]["quotes"].append(item.quote)
                continue
            source = self.sources.get(item.source_id)
            by_id[item.source_id] = {
                "source_id": item.source_id,
                "pmid": pmid_of(item.source_id),
                "display_id": source.display_id if source else item.source_id,
                "title": source.title if source else "",
                "quote": item.quote or item.text,
                "quotes": [item.quote or item.text],
                "snippet": source.snippet(item.quote) if source else _clip(item.text, 520),
                "score": round(item.score, 3),
                "demo": bool(source.demo) if source else False,
                "cited": item.source_id in citations,
            }
        return list(by_id.values())

    def _merge_graph(self, graph, selected, entity_map, citations):
        nodes = {node["id"]: node for node in graph.get("nodes", [])}
        edges = list(graph.get("edges", []))
        for item in selected:
            source_node = f"src:{item.source_id}"
            if source_node not in nodes:
                display = self.sources.get(item.source_id)
                nodes[source_node] = {
                    "id": source_node,
                    "label": display.display_id if display else item.source_id,
                    "type": "Source",
                    "seed": False,
                    "kind": "source",
                    "source_id": item.source_id,
                }
            if item.relation:
                for edge in edges:
                    if edge.get("source_id") == item.source_id and edge.get("kind") == "relation":
                        edge["source_node"] = source_node
        return {"nodes": list(nodes.values()), "edges": edges}

    def _source_relevant(self, source_id: str, seeds, question: str) -> bool:
        source = self.sources.get(source_id)
        if source is None:
            return True
        text = source.text.lower()
        if not seeds:
            return True
        hits = sum(1 for seed in seeds if seed.name.lower() in text)
        needed = 1 if len(seeds) <= 2 else 2
        return hits >= needed or self._overlap(question, source.text) >= 4

    @staticmethod
    def _fallback_entity_ok(entity, question: str) -> bool:
        name = (getattr(entity, "name", "") or "").lower().strip()
        if not name:
            return False
        lowered = question.lower()
        if name in lowered and len(name) >= 3:
            return True
        question_tokens = set(re.findall(r"[a-z0-9'-]{4,}", lowered))
        name_tokens = set(re.findall(r"[a-z0-9'-]{4,}", name))
        return bool(question_tokens & name_tokens)

    def _superseded(self, graph_slice):
        if graph_slice is None:
            return []
        out = []
        for relation in graph_slice.relations:
            if getattr(relation, "is_current", True):
                continue
            props = relation.properties or {}
            out.append(
                {
                    "relation": f"{relation.from_entity} -[{relation.type}]-> {relation.to_entity}",
                    "invalidated_at": getattr(relation, "invalidated_at", None),
                    "quote": props.get("evidence", ""),
                }
            )
        return out

    async def _neighbor_slice(self, seed_ids: list[str], *, as_of: str | None = None) -> GraphSlice:
        entities: dict[str, object] = {}
        relations: dict[str, object] = {}
        for seed_id in seed_ids[:6]:
            result = await self.graph.neighbors(
                seed_id,
                depth=2,
                direction="both",
                limit=25,
                as_of=as_of,
            )
            for neighbor in result.neighbors:
                entities[neighbor.entity.id] = neighbor.entity
            for relation in result.relations:
                relations[relation.id] = relation
        return GraphSlice(entities=list(entities.values()), relations=list(relations.values()))

    def _refusal(
        self,
        question,
        terms,
        missing,
        reason,
        *,
        latency_ms,
        gate,
        gate_ms,
        seed_debug,
        as_of,
        plan=None,
    ):
        label = f"Insufficient evidence. Missing from the indexed corpus: {reason}."
        if missing:
            label = (
                "INSUFFICIENT EVIDENCE. VeriMed refuses to guess because these concepts are "
                f"not grounded in the indexed corpus: {', '.join(missing[:6])}."
            )
        return {
            "status": "REFUSED_MISSING_EVIDENCE",
            "verdict": "insufficient",
            "verdict_display": "insufficient",
            "answer_type": "yes_no",
            "answer": label,
            "confidence": 0.9,
            "latency_ms": latency_ms,
            "reader": self.reader_name,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0},
            "backend": type(getattr(self.graph, "store", None)).__name__,
            "steps": [
                {
                    "name": "Ontology & coverage gate",
                    "status": "warn",
                    "detail": ", ".join(missing[:5]) or reason,
                    "ms": gate_ms,
                },
                {"name": "HydraDB multi-hop traversal", "status": "warn", "detail": "no grounded evidence path", "ms": 0},
                {"name": "Grounded clinical synthesis", "status": "pass", "detail": "safety refusal", "ms": 0},
            ],
            "sources": [],
            "paths": [],
            "graph": {"nodes": [], "edges": []},
            "temporal": {"as_of": as_of, "superseded": [], "note": ""},
            "context_preview": "",
            "seed_debug": seed_debug,
            "plan": plan.as_dict() if plan is not None else {},
        }

    @staticmethod
    def _sentences(text: str) -> list[str]:
        from .clinical import split_sentences

        return split_sentences(text) or [text]

    @staticmethod
    def _overlap(question: str, sentence: str) -> int:
        q = {token for token in re.findall(r"[a-z0-9]{3,}", question.lower())}
        s = {token for token in re.findall(r"[a-z0-9]{3,}", sentence.lower())}
        return len(q & s)

    async def ingest_text(self, payload: dict) -> dict:
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError("text is required")
        source_id = str(payload.get("source_id") or "").strip()
        if not source_id:
            raise ValueError("source_id is required")
        title = str(payload.get("title") or source_id)
        event_time = payload.get("event_time") or None
        replace = bool(payload.get("replace", False))
        document = self.extractor.extract_document(
            text, source_id=source_id, event_time=event_time
        )
        result = await self.graph.insert.text(
            text,
            source_id=source_id,
            event_time=event_time,
            replace_source=replace,
            metadata={"kind": "live", "title": title},
            facts=document.extraction,
        )
        self.sources.register(
            Source(
                source_id=source_id,
                pubid=pmid_of(source_id),
                title=title,
                text=text,
                demo=True,
                event_time=event_time,
                year=int(str(event_time)[:4]) if event_time and str(event_time)[:4].isdigit() else None,
            )
        )
        self.sources.save()
        self.vector.add_document(source_id, pmid_of(source_id), text)
        return {
            "source_id": source_id,
            "entities": len(document.entities),
            "relations": document.relation_count,
            "warnings": [w.model_dump() if hasattr(w, "model_dump") else str(w) for w in result.warnings],
        }


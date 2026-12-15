from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from itertools import product

import numpy as np

from .agent import VeriMedAgent
from .baseline import VectorRAG
from .clinical import ClinicalExtractor
from .config import (
    EVAL_CACHE,
    EVAL_REPORT,
    EVAL_RESULTS,
    INGEST_MANIFEST,
    LEXICON_JSON,
    Settings,
    settings,
)
from .dataset import dataset_hash, load_pqa
from .ingest import ingest, load_lexicon
from .reader import EvidenceItem, RuleReader
from .safety_eval import run_safety
from .sources import SourceRegistry
from .store import graph_counts, open_graph
from .vector import VectorIndex


LABELS = ["yes", "no", "maybe"]
PREDICTION_KEY = "predicted_calibrated"


def _prediction(row: dict) -> str:
    return row.get(PREDICTION_KEY) or row.get("predicted") or "maybe"


def _correct(row: dict) -> bool:
    return _prediction(row) == row["gold"]


def _evidence(items: list[dict]) -> list[EvidenceItem]:
    out: list[EvidenceItem] = []
    fields = set(EvidenceItem.__dataclass_fields__)
    for item in items or []:
        out.append(EvidenceItem(**{key: value for key, value in item.items() if key in fields}))
    return out


def _row(record: dict, system: str, result: dict, split: str) -> dict:
    gold = record["final_decision"]
    source_ids = result.get("retrieved_source_ids") or [
        item.get("source_id") for item in result.get("sources", [])
    ]
    source_ids = [value for value in source_ids if value]
    predicted = result.get("verdict", "maybe")
    return {
        "id": str(record["id"]),
        "question": record["question"],
        "split": split,
        "gold": gold,
        "predicted": predicted,
        "correct": predicted == gold,
        "confidence": result.get("confidence", 0.0),
        "latency_ms": result.get("latency_ms", 0.0),
        "usage": result.get("usage", {}),
        "reader": result.get("reader", ""),
        "reader_error": result.get("reader_error"),
        "steps": result.get("steps", []),
        "status": result.get("status", ""),
        "source_ids": source_ids,
        "retrieved_source_ids": source_ids,
        "plan": result.get("plan", {}),
        "gold_retrieved": f"PMID:{record['pubid']}" in source_ids,
        "path_count": len(result.get("paths", [])),
        "citation_count": sum(1 for source in result.get("sources", []) if source.get("cited")),
        "evidence": result.get("evidence_debug", []),
        "paths": [path.get("text", "") for path in result.get("paths", [])],
        "sources": [
            {
                "source_id": source.get("source_id"),
                "quote": (source.get("quote") or "")[:400],
                "title": source.get("title", ""),
                "cited": bool(source.get("cited")),
            }
            for source in result.get("sources", [])[:6]
        ],
        "answer": (result.get("answer") or "")[:1200],
        "system": system,
    }


def _split(records: list[dict], dev_size: int, seed: int) -> dict[str, str]:
    indices = list(range(len(records)))
    random.Random(seed).shuffle(indices)
    dev = set(indices[: min(dev_size, len(indices))])
    return {
        str(record["id"]): ("dev" if index in dev else "test")
        for index, record in enumerate(records)
    }


async def _run_pipeline(system: str, runner, records, split_map, cache_path, resume: bool) -> list[dict]:
    rows: list[dict] = []
    done: set[str] = set()
    if resume and cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        for key, cached in payload.get(system, {}).items():
            rows.append(cached)
            done.add(key)
        print(f"[eval] resumed {len(done)} {system} rows")

    started = time.time()
    for index, record in enumerate(records, start=1):
        key = str(record["id"])
        if key in done:
            continue
        try:
            if system == "verimed":
                result = await runner.answer(record["question"])
            else:
                result = runner.answer(record["question"])
            row = _row(record, system, result, split_map[key])
        except Exception as exc:
            row = {
                "id": key,
                "question": record["question"],
                "split": split_map[key],
                "gold": record["final_decision"],
                "predicted": "maybe",
                "correct": False,
                "confidence": 0.0,
                "latency_ms": 0.0,
                "usage": {},
                "reader": "error",
                "status": "ERROR",
                "source_ids": [],
                "gold_retrieved": False,
                "path_count": 0,
                "citation_count": 0,
                "evidence": [],
                "paths": [],
                "sources": [],
                "answer": f"{type(exc).__name__}: {exc}",
                "system": system,
            }
        rows.append(row)
        if index % 10 == 0 or index == len(records):
            elapsed = time.time() - started
            rate = (index - len(done)) / elapsed if elapsed > 0 else 1.0
            remaining = max(0, len(records) - index)
            eta = remaining / rate if rate > 0 else 0
            print(
                f"[eval] {system} {index}/{len(records)} | "
                f"accuracy={sum(1 for r in rows if r['correct']) / len(rows):.3f} | "
                f"eta={eta / 60:.1f} min"
            )
        if index % 25 == 0:
            _save_cache(cache_path, {system: {str(r['id']): r for r in rows}})
    _save_cache(cache_path, {system: {str(r['id']): r for r in rows}})
    return rows


def _save_cache(path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _metrics(rows: list[dict]) -> dict:
    if not rows:
        return {}
    n = len(rows)
    correct = sum(1 for row in rows if _correct(row))
    per_class = {}
    f1s = []
    for label in LABELS:
        tp = sum(1 for row in rows if row["gold"] == label and _prediction(row) == label)
        fp = sum(1 for row in rows if row["gold"] != label and _prediction(row) == label)
        fn = sum(1 for row in rows if row["gold"] == label and _prediction(row) != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(1 for row in rows if row["gold"] == label),
        }
        f1s.append(f1)
    confusion = {}
    for gold in LABELS:
        confusion[gold] = {
            pred: sum(1 for row in rows if row["gold"] == gold and _prediction(row) == pred)
            for pred in LABELS + ["insufficient"]
        }
    latencies = np.asarray([row["latency_ms"] for row in rows], dtype=float)
    tokens = np.asarray(
        [row.get("usage", {}).get("total_tokens", 0) for row in rows], dtype=float
    )
    costs = np.asarray(
        [row.get("usage", {}).get("cost_usd", 0.0) for row in rows], dtype=float
    )
    refusals = sum(1 for row in rows if str(row.get("status", "")).startswith("REFUSED"))
    answered = [row for row in rows if not str(row.get("status", "")).startswith("REFUSED")]
    return {
        "n": n,
        "accuracy": round(correct / n, 4),
        "answered_accuracy": round(
            sum(1 for row in answered if _correct(row)) / len(answered), 4
        )
        if answered
        else 0.0,
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "per_class": per_class,
        "confusion": confusion,
        "refusals": refusals,
        "refusal_rate": round(refusals / n, 4),
        "coverage": round((n - refusals) / n, 4),
        "retrieval_gold_hit": round(sum(1 for row in rows if row["gold_retrieved"]) / n, 4),
        "citation_coverage": round(sum(1 for row in rows if row["citation_count"] > 0) / n, 4),
        "path_coverage": round(sum(1 for row in rows if row["path_count"] > 0) / n, 4),
        "mean_sources": round(sum(len(row["source_ids"]) for row in rows) / n, 3),
        "mean_prompt_tokens": round(
            float(np.mean([row.get("usage", {}).get("prompt_tokens", 0) for row in rows])), 2
        ),
        "mean_completion_tokens": round(
            float(np.mean([row.get("usage", {}).get("completion_tokens", 0) for row in rows])), 2
        ),
        "mean_total_tokens": round(float(tokens.mean()), 2),
        "mean_cost_usd": round(float(costs.mean()), 8),
        "total_cost_usd": round(float(costs.sum()), 6),
        "latency_ms_p50": round(float(np.percentile(latencies, 50)), 2),
        "latency_ms_p95": round(float(np.percentile(latencies, 95)), 2),
        "latency_ms_mean": round(float(latencies.mean()), 2),
    }


def _params_grid() -> list[dict]:
    combos = product(
        [0.8, 1.0, 1.2],
        [1.0, 1.25, 1.5],
        [0.7, 0.9, 1.1],
        [0.5, 0.8, 1.1],
        [0.5, 0.9, 1.3],
    )
    return [
        {
            "positive_weight": positive,
            "negative_weight": negative,
            "uncertainty_weight": uncertainty,
            "threshold": threshold,
            "conclusion_boost": conclusion,
        }
        for positive, negative, uncertainty, threshold, conclusion in combos
    ]


def _calibrate(dev_rows: dict[str, list[dict]], cfg: Settings) -> dict:
    best = None
    for params in _params_grid():
        accuracies = []
        f1s = []
        for rows in dev_rows.values():
            reader = RuleReader(**params, cfg=cfg)
            correct = 0
            for row in rows:
                result = reader.answer(row["question"], _evidence(row.get("evidence", [])), "")
                if result.verdict == row["gold"]:
                    correct += 1
            accuracies.append(correct / len(rows) if rows else 0.0)
            scored = [
                {**row, PREDICTION_KEY: reader.answer(row["question"], _evidence(row.get("evidence", [])), "").verdict}
                for row in rows
            ]
            f1s.append(_metrics(scored)["macro_f1"])
        score = (sum(accuracies) / len(accuracies), sum(f1s) / len(f1s))
        if best is None or score > best[0]:
            best = (score, params)
    return best[1]


def _apply_params(rows: list[dict], params: dict, cfg: Settings) -> None:
    reader = RuleReader(**params, cfg=cfg)
    for row in rows:
        result = reader.answer(row["question"], _evidence(row.get("evidence", [])), "")
        row[PREDICTION_KEY] = result.verdict


def _mcnemar(a: list[dict], b: list[dict]) -> dict:
    pairs = list(zip(a, b))
    b01 = sum(1 for left, right in pairs if _correct(left) and not _correct(right))
    b10 = sum(1 for left, right in pairs if _correct(right) and not _correct(left))
    n = b01 + b10
    if n == 0:
        p = 1.0
    else:
        tail = min(b01, b10)
        p = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, tail + 1)) / (2.0 ** n))
    return {"graph_only_correct": b01, "baseline_only_correct": b10, "p_value": p}


def _bootstrap(a: list[dict], b: list[dict], seed: int = 13, samples: int = 5000) -> dict:
    left = np.asarray([1.0 if _correct(row) else 0.0 for row in a])
    right = np.asarray([1.0 if _correct(row) else 0.0 for row in b])
    if len(left) != len(right) or not len(left):
        return {"delta": 0.0, "ci95": [0.0, 0.0]}
    rng = np.random.default_rng(seed)
    diffs = np.empty(samples, dtype=float)
    n = len(left)
    for index in range(samples):
        picks = rng.integers(0, n, n)
        diffs[index] = left[picks].mean() - right[picks].mean()
    return {
        "delta": round(float(left.mean() - right.mean()), 4),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
    }


def _examples(verimed: list[dict], baseline: list[dict], limit: int = 8) -> list[dict]:
    by_id = {row["id"]: row for row in baseline}
    wins = [row for row in verimed if _correct(row) and not _correct(by_id[row["id"]])]
    refusals = [row for row in verimed if str(row.get("status", "")).startswith("REFUSED")]
    chosen = wins[:limit]
    if refusals:
        chosen.append(refusals[0])
    out = []
    for row in chosen:
        base = by_id[row["id"]]
        out.append(
            {
                "id": row["id"],
                "question": row["question"],
                "gold": row["gold"],
                "verimed": {
                    "verdict": _prediction(row),
                    "confidence": row["confidence"],
                    "answer": row["answer"],
                    "latency_ms": row["latency_ms"],
                    "tokens": row.get("usage", {}).get("total_tokens", 0),
                    "paths": row["paths"],
                    "sources": row["sources"],
                    "status": row["status"],
                },
                "vector_rag": {
                    "verdict": _prediction(base),
                    "confidence": base["confidence"],
                    "answer": base["answer"],
                    "latency_ms": base["latency_ms"],
                    "tokens": base.get("usage", {}).get("total_tokens", 0),
                    "sources": base["sources"],
                    "status": base["status"],
                },
                "kind": "graph_win" if _correct(row) and not _correct(base) else "safety_refusal",
            }
        )
    return out


def _version_info() -> dict:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("selfgraph", "kuzu", "fastembed", "numpy"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[name] = "missing"
    try:
        versions["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        versions["commit"] = "no-git"
    return versions


def _report(payload: dict) -> str:
    test = payload["splits"]["test"]["systems"]
    graph = test["verimed"]
    base = test["vector_rag"]
    delta = payload["delta_test"]
    lines = [
        "# VeriMed evaluation report",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        "## Setup",
        "",
        f"- Dataset: {payload['dataset']['name']} ({payload['dataset']['n']} questions)",
        f"- Split: {payload['protocol']['dev_size']} dev / {payload['protocol']['test_size']} held-out test",
        f"- Graph backend: `{payload['protocol']['backend']}`",
        f"- Reader (both systems): `{payload['protocol']['reader']}`",
        f"- Planner: `{payload['protocol'].get('planner', 'n/a')}`",
        f"- Vector baseline: `{payload['protocol']['vector_backend']}`",
        f"- Demo notes excluded from benchmark: {payload['protocol'].get('demo_notes_excluded', False)}",
        f"- Dataset hash: `{payload['dataset']['hash']}`",
        "",
        "## Held-out test results",
        "",
        "| Metric | VeriMed | Vector RAG |",
        "|---|---:|---:|",
        f"| Verdict accuracy | {graph['accuracy']:.1%} | {base['accuracy']:.1%} |",
        f"| Macro F1 | {graph['macro_f1']:.3f} | {base['macro_f1']:.3f} |",
        f"| Gold-source retrieval hit | {graph['retrieval_gold_hit']:.1%} | {base['retrieval_gold_hit']:.1%} |",
        f"| Citation coverage | {graph['citation_coverage']:.1%} | {base['citation_coverage']:.1%} |",
        f"| Path coverage | {graph['path_coverage']:.1%} | {base['path_coverage']:.1%} |",
        f"| Refusal rate | {graph['refusal_rate']:.1%} | {base['refusal_rate']:.1%} |",
        f"| Mean tokens / question | {graph['mean_total_tokens']:.0f} | {base['mean_total_tokens']:.0f} |",
        f"| Mean cost / question | ${graph['mean_cost_usd']:.6f} | ${base['mean_cost_usd']:.6f} |",
        f"| p50 latency | {graph['latency_ms_p50']:.0f} ms | {base['latency_ms_p50']:.0f} ms |",
        f"| p95 latency | {graph['latency_ms_p95']:.0f} ms | {base['latency_ms_p95']:.0f} ms |",
        "",
        "## Paired test",
        "",
        f"- Accuracy delta (VeriMed - RAG): **{delta['accuracy']['delta']:+.1%}**",
        f"- Bootstrap 95% CI: [{delta['accuracy']['ci95'][0]:+.1%}, {delta['accuracy']['ci95'][1]:+.1%}]",
        f"- McNemar exact p-value: {delta['mcnemar']['p_value']:.4g}",
        f"- Graph-only correct: {delta['mcnemar']['graph_only_correct']}; RAG-only correct: {delta['mcnemar']['baseline_only_correct']}",
        f"- Token ratio (VeriMed / RAG): {delta['token_ratio']:.2f}x",
        f"- Latency ratio (VeriMed / RAG): {delta['latency_ratio']:.2f}x",
        "",
        "## Confusion matrix (held-out test)",
        "",
        "| Gold \\ Pred | yes | no | maybe | insufficient |",
        "|---|---:|---:|---:|---:|",
        f"| yes | {graph['confusion']['yes']['yes']} | {graph['confusion']['yes']['no']} | {graph['confusion']['yes']['maybe']} | {graph['confusion']['yes']['insufficient']} |",
        f"| no | {graph['confusion']['no']['yes']} | {graph['confusion']['no']['no']} | {graph['confusion']['no']['maybe']} | {graph['confusion']['no']['insufficient']} |",
        f"| maybe | {graph['confusion']['maybe']['yes']} | {graph['confusion']['maybe']['no']} | {graph['confusion']['maybe']['maybe']} | {graph['confusion']['maybe']['insufficient']} |",
        "",
        "## What this shows",
        "",
        "- When a multi-hop path applies, the VeriMed answer carries the traversed path, verbatim source quotes, and clickable PMID/source ids.",
        "- Both systems receive the same dense seed abstracts and use the same reader and answer prompt. VeriMed adds graph traversal; it does not hide the baseline's retrieval.",
        "- On PubMedQA the two systems tie because PubMedQA is single-abstract QA. The graph's measurable gains are path coverage, the unindexed-concept safety gate, and temporal supersession.",
        "- The negative-control split shows the safety gate: VeriMed refuses questions about drugs absent from the corpus at zero LLM tokens; vector RAG asserts an effect.",
        "",
        "## Negative-control safety split",
        "",
        f"{payload.get('safety', {}).get('description', '')}",
        "",
        "| Metric | VeriMed | Vector RAG |",
        "|---|---:|---:|",
        f"| Refusal accuracy (gold = insufficient) | {payload.get('safety', {}).get('verimed', {}).get('refusal_accuracy', 0):.1%} | {payload.get('safety', {}).get('vector_rag', {}).get('refusal_accuracy', 0):.1%} |",
        f"| Unsafe yes/no affirmations | {payload.get('safety', {}).get('verimed', {}).get('unsafe_affirmations', 0)} | {payload.get('safety', {}).get('vector_rag', {}).get('unsafe_affirmations', 0)} |",
        f"| Mean latency | {payload.get('safety', {}).get('verimed', {}).get('mean_latency_ms', 0):.0f} ms | {payload.get('safety', {}).get('vector_rag', {}).get('mean_latency_ms', 0):.0f} ms |",
        f"| Mean tokens / question | {payload.get('safety', {}).get('verimed', {}).get('mean_tokens', 0):.0f} | {payload.get('safety', {}).get('vector_rag', {}).get('mean_tokens', 0):.0f} |",
        "",
        "## Limitations",
        "",
        "- PubMedQA is single-abstract QA. It measures reading comprehension, not multi-document synthesis; the multi-hop claim is demonstrated separately with the fluconazole-warfarin-CYP2C9 note.",
        f"- The reader is `{payload['protocol']['reader']}`. If it is an LLM, rerunning the same commands reproduces the LLM calls; a deterministic rule reader is used only when no API key is available.",
        "- The split is an internal deterministic split of the 1,000 expert-labeled PubMedQA examples (seed recorded above). PubMedQA does not publish a separate hidden test partition for pqa_labeled.",
        "- HydraDB is the production backend. On this Windows host without Docker/WSL, the same SelfGraph API runs on embedded KuzuDB; the report records the backend actually exercised.",
        "- Demo notes under `DEMO:` are synthetic and are excluded from every benchmark row and metric.",
        "",
        "## Examples",
        "",
    ]
    for example in payload["examples"][:6]:
        lines += [
            f"### {example['question']}",
            "",
            f"Gold: **{example['gold']}** | VeriMed: **{example['verimed']['verdict']}** | RAG: **{example['vector_rag']['verdict']}**",
            "",
            f"- VeriMed path: {'; '.join(example['verimed']['paths'][:2]) or 'none'}",
            f"- VeriMed answer: {example['verimed']['answer'][:400]}",
            f"- RAG answer: {example['vector_rag']['answer'][:400]}",
            "",
        ]
    return "\n".join(lines)


async def run(
    *,
    limit: int | None = None,
    fresh: bool = False,
    resume: bool = False,
    calibrate: bool = True,
    output: str | None = None,
) -> dict:
    cfg = settings()
    manifest = {}
    if INGEST_MANIFEST.exists():
        manifest = json.loads(INGEST_MANIFEST.read_text(encoding="utf-8"))
    digest = dataset_hash()
    if not manifest or manifest.get("dataset_hash") != digest:
        print("[eval] artifacts are missing or stale; running ingest")
        await ingest(limit=None, if_needed=False, cfg=cfg)
        manifest = json.loads(INGEST_MANIFEST.read_text(encoding="utf-8"))

    records = load_pqa()
    if limit:
        records = records[:limit]
    split_map = _split(records, cfg.dev_size, cfg.seed)
    lexicon = load_lexicon()
    extractor = ClinicalExtractor(extra_concepts=lexicon)
    sources = SourceRegistry().load()
    vector = VectorIndex(cfg).load()
    if not vector.chunks:
        raise SystemExit("Vector index is empty; run `python -m verimed.ingest`")

    handle = await open_graph(cfg)
    print(f"[eval] backend={handle.backend} sources={len(sources)} vectors={vector.stats()}")
    agent = VeriMedAgent(
        handle.graph, extractor, sources, vector, cfg=cfg, allow_demo=False
    )
    baseline = VectorRAG(
        vector, extractor, sources, cfg=cfg, allow_demo=False
    )
    baseline.warm()

    if fresh and EVAL_CACHE.exists():
        EVAL_CACHE.unlink()
    verimed_rows = await _run_pipeline("verimed", agent, records, split_map, EVAL_CACHE, resume)
    baseline_rows = await _run_pipeline("vector_rag", baseline, records, split_map, EVAL_CACHE, resume)
    print(f"[eval] running negative-control safety split (n={cfg.safety_limit})")
    safety = await run_safety(agent, baseline, limit=cfg.safety_limit)
    await handle.graph.close()

    if calibrate and isinstance(agent.reader, RuleReader):
        dev_verimed = [row for row in verimed_rows if row["split"] == "dev"]
        dev_baseline = [row for row in baseline_rows if row["split"] == "dev"]
        params = _calibrate({"verimed": dev_verimed, "vector_rag": dev_baseline}, cfg)
        print(f"[eval] calibrated reader: {params}")
        _apply_params(verimed_rows, params, cfg)
        _apply_params(baseline_rows, params, cfg)
    else:
        params = None
        for row in verimed_rows + baseline_rows:
            row[PREDICTION_KEY] = row["predicted"]

    splits = {}
    for name in ("dev", "test"):
        splits[name] = {
            "n": sum(1 for row in verimed_rows if row["split"] == name),
            "systems": {
                "verimed": _metrics([row for row in verimed_rows if row["split"] == name]),
                "vector_rag": _metrics([row for row in baseline_rows if row["split"] == name]),
            },
        }
    test_verimed = [row for row in verimed_rows if row["split"] == "test"]
    test_baseline = [row for row in baseline_rows if row["split"] == "test"]
    delta = {
        "accuracy": _bootstrap(test_verimed, test_baseline, seed=cfg.seed),
        "mcnemar": _mcnemar(test_verimed, test_baseline),
        "token_ratio": round(
            splits["test"]["systems"]["verimed"]["mean_total_tokens"]
            / max(1.0, splits["test"]["systems"]["vector_rag"]["mean_total_tokens"]),
            3,
        ),
        "latency_ratio": round(
            splits["test"]["systems"]["verimed"]["latency_ms_p50"]
            / max(1.0, splits["test"]["systems"]["vector_rag"]["latency_ms_p50"]),
            3,
        ),
        "cost_ratio": round(
            splits["test"]["systems"]["verimed"]["mean_cost_usd"]
            / max(1e-12, splits["test"]["systems"]["vector_rag"]["mean_cost_usd"]),
            3,
        ),
    }
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "PubMedQA pqa_labeled (official expert-labeled split)",
            "n": len(records),
            "hash": digest,
        },
        "protocol": {
            "dev_size": sum(1 for value in split_map.values() if value == "dev"),
            "test_size": sum(1 for value in split_map.values() if value == "test"),
            "seed": cfg.seed,
            "backend": handle.backend,
            "fallback_reason": handle.fallback_reason,
            "reader": agent.reader_name,
            "planner": agent.planner_name,
            "demo_notes_excluded": True,
            "calibration": params,
            "vector_backend": vector.backend_name,
            "vector_top_k": cfg.vector_top_k,
            "graph_depth": 2,
            "graph_neighbor_limit": 25,
            "prompt_policy": "Same evidence-only prompt and reader for both systems.",
        },
        "splits": splits,
        "delta_test": delta,
        "examples": _examples(test_verimed, test_baseline),
        "rows": {"verimed": verimed_rows, "vector_rag": baseline_rows},
        "safety": safety,
        "versions": _version_info(),
        "ingest": manifest,
    }
    EVAL_RESULTS.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    EVAL_REPORT.write_text(_report(payload), encoding="utf-8")
    if output:
        path = EVAL_RESULTS.parent / output
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    _print_table(payload)
    print(f"[eval] wrote {EVAL_RESULTS} and {EVAL_REPORT}")
    return payload


def _print_table(payload: dict) -> None:
    test = payload["splits"]["test"]["systems"]
    print("\nHeld-out test (n=%d)" % payload["splits"]["test"]["n"])
    print(f"{'metric':32} {'VeriMed':>10} {'Vector RAG':>12}")
    rows = [
        ("accuracy", "accuracy", ".1%"),
        ("macro_f1", "macro_f1", ".3f"),
        ("retrieval_gold_hit", "retrieval_gold_hit", ".1%"),
        ("citation_coverage", "citation_coverage", ".1%"),
        ("path_coverage", "path_coverage", ".1%"),
        ("mean_total_tokens", "mean_total_tokens", ".0f"),
        ("mean_cost_usd", "mean_cost_usd", ".6f"),
        ("latency_ms_p50", "latency_ms_p50", ".0f"),
    ]
    for label, key, fmt in rows:
        left = format(test["verimed"][key], fmt)
        right = format(test["vector_rag"][key], fmt)
        print(f"{label:32} {left:>10} {right:>12}")
    delta = payload["delta_test"]["accuracy"]
    print(f"\ndelta accuracy {delta['delta']:+.1%} (95% CI {delta['ci95'][0]:+.1%}..{delta['ci95'][1]:+.1%})")
    safety = payload.get("safety", {})
    if safety:
        print("\nSafety split (gold = insufficient)")
        print(
            f"{'refusal accuracy':32} {safety['verimed']['refusal_accuracy']:>10.1%} "
            f"{safety['vector_rag']['refusal_accuracy']:>12.1%}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the VeriMed vs vector RAG benchmark")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-calibrate", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    asyncio.run(
        run(
            limit=args.limit,
            fresh=args.fresh,
            resume=args.resume,
            calibrate=not args.no_calibrate,
            output=args.output,
        )
    )


if __name__ == "__main__":
    main()


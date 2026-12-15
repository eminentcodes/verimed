from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from .clinical import ClinicalExtractor, build_lexicon
from .config import (
    GRAPH_DIR,
    INDEX_DIR,
    INGEST_MANIFEST,
    LEXICON_JSON,
    Settings,
    settings,
)
from .dataset import dataset_hash, demo_notes, load_pqa
from .sources import Source, SourceRegistry
from .store import graph_counts, open_graph
from .vector import CHUNKS_PATH, META_PATH, VECTORS_PATH, VectorIndex


def load_lexicon() -> list[str]:
    if not LEXICON_JSON.exists():
        return []
    payload = json.loads(LEXICON_JSON.read_text(encoding="utf-8"))
    return list(payload.get("terms", []))


def _save_lexicon(terms: list[str], digest: str) -> None:
    LEXICON_JSON.write_text(
        json.dumps({"dataset_hash": digest, "count": len(terms), "terms": terms}, indent=1),
        encoding="utf-8",
    )


def _manifest_matches(limit: int | None, digest: str) -> bool:
    if not INGEST_MANIFEST.exists():
        return False
    try:
        manifest = json.loads(INGEST_MANIFEST.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        manifest.get("dataset_hash") == digest
        and manifest.get("limit") == limit
        and bool(manifest.get("completed"))
    )


def _clear_local(cfg: Settings) -> None:
    if cfg.store.lower() in {"hydra", "hydradb", "bolt"}:
        raise SystemExit(
            "Refusing to delete a HydraDB graph automatically. Use the HydraDB admin "
            "tools or a fresh namespace for a clean rebuild."
        )
    for path in (cfg.kuzu_path, Path(str(cfg.kuzu_path) + ".wal"), Path(str(cfg.kuzu_path) + ".lock")):
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    for path in (VECTORS_PATH, CHUNKS_PATH, META_PATH, INGEST_MANIFEST):
        if path.exists():
            path.unlink()


async def ingest(
    *,
    limit: int | None = None,
    rebuild: bool = False,
    include_demo: bool = True,
    if_needed: bool = False,
    cfg: Settings | None = None,
) -> dict:
    cfg = cfg or settings()
    started = time.time()
    records = load_pqa()
    if limit:
        records = records[:limit]
    digest = dataset_hash()
    if rebuild:
        _clear_local(cfg)
    if if_needed and _manifest_matches(limit, digest):
        print("[ingest] manifest is current; skipping")
        return json.loads(INGEST_MANIFEST.read_text(encoding="utf-8"))

    lexicon = load_lexicon()
    if not lexicon or not LEXICON_JSON.exists():
        print("[ingest] building corpus-adapted clinical lexicon")
        lexicon = build_lexicon([record["text"] for record in records], max_terms=3500)
        _save_lexicon(lexicon, digest)
    print(f"[ingest] {len(records)} abstracts, {len(lexicon)} learned concepts")

    extractor = ClinicalExtractor(extra_concepts=lexicon)
    sources = SourceRegistry()
    if rebuild:
        sources.reset()
    sources.load()

    handle = await open_graph(cfg)
    graph = handle.graph
    print(f"[ingest] graph backend: {handle.backend}")
    if handle.fallback_reason:
        print(f"[ingest] note: {handle.fallback_reason}")

    entity_total = 0
    relation_total = 0
    failures: list[dict] = []
    for index, record in enumerate(records, start=1):
        source_id = f"PMID:{record['pubid']}"
        try:
            document = extractor.extract_document(record["text"], source_id=source_id)
            await graph.insert.text(
                record["text"],
                source_id=source_id,
                metadata={"pubid": str(record["pubid"]), "kind": "pubmedqa"},
                facts=document.extraction,
            )
            sources.register(
                Source(
                    source_id=source_id,
                    pubid=str(record["pubid"]),
                    title=record["question"],
                    text=record["text"],
                    year=None,
                    extra={"final_decision": record["final_decision"]},
                )
            )
            entity_total += len(document.entities)
            relation_total += document.relation_count
        except Exception as exc:
            failures.append({"source_id": source_id, "error": f"{type(exc).__name__}: {exc}"})
            if len(failures) <= 5:
                print(f"[ingest] failed {source_id}: {exc}")
        if index % 25 == 0 or index == len(records):
            print(f"[ingest] graph {index}/{len(records)} | entities={entity_total} relations={relation_total}")

    if include_demo:
        for note in demo_notes():
            document = extractor.extract_document(
                note["text"], source_id=note["source_id"], event_time=note["event_time"]
            )
            await graph.insert.text(
                note["text"],
                source_id=note["source_id"],
                event_time=note["event_time"],
                metadata={"kind": "demo", "title": note["title"]},
                facts=document.extraction,
            )
            sources.register(
                Source(
                    source_id=note["source_id"],
                    pubid=None,
                    title=note["title"],
                    text=note["text"],
                    demo=True,
                    event_time=note["event_time"],
                    year=int(note["event_time"][:4]),
                )
            )
            entity_total += len(document.entities)
            relation_total += document.relation_count

    sources.save()

    print("[ingest] building dense vector baseline index")
    vector = VectorIndex(cfg)
    document_rows = [
        (f"PMID:{record['pubid']}", str(record["pubid"]), record["text"])
        for record in records
    ]
    if include_demo:
        document_rows.extend(
            (note["source_id"], None, note["text"]) for note in demo_notes()
        )
    vector.build(document_rows)

    counts = await graph_counts(handle)
    manifest = {
        "completed": True,
        "backend": handle.backend,
        "fallback_reason": handle.fallback_reason,
        "dataset": "PubMedQA pqa_labeled",
        "dataset_hash": digest,
        "limit": limit,
        "documents": len(records),
        "demo_notes": len(demo_notes()) if include_demo else 0,
        "extracted_entities": entity_total,
        "extracted_relations": relation_total,
        "graph_counts": counts,
        "lexicon_size": len(lexicon),
        "vector": vector.stats(),
        "failures": failures,
        "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - started, 2),
    }
    INGEST_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[ingest] done in {manifest['elapsed_seconds']}s -> {INGEST_MANIFEST}")
    await graph.close()
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the VeriMed graph and vector index")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--no-demo", action="store_true")
    parser.add_argument("--if-needed", action="store_true")
    args = parser.parse_args()
    asyncio.run(
        ingest(
            limit=args.limit,
            rebuild=args.rebuild,
            include_demo=not args.no_demo,
            if_needed=args.if_needed,
        )
    )


if __name__ == "__main__":
    main()


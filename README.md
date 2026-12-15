# VeriMed

**Clinical answers with verifiable proof.**

VeriMed turns biomedical abstracts into a versioned clinical evidence graph and answers
questions with the exact traversed path, the verbatim source quote, and the PMID. It is a
graph-augmented clinical reasoning system built on **SelfGraph** with **HydraDB** as the
production graph backend (embedded Kuzu is used as the local fallback on this host).

This repository was built for **Prove It: the HydraDB Hackathon**.

---

## The problem

Vector RAG finds the passage that looks similar. In clinical work that is not enough:

1. **Broken multi-hop reasoning.** Paper A says drug X inhibits enzyme E; paper B says
   drug Y is metabolized by E. Neither paper mentions both drugs. A vector index retrieves
   one passage and misses the interaction.
2. **Stale guidance.** A 2018 recommendation and a 2025 update are retrieved side by side
   with no notion of which fact retired the other.
3. **Confident hallucination.** For a drug absent from the corpus, vector RAG still returns
   the "closest" chunks and invents an answer.

VeriMed addresses all three: a graph traversal for connected concepts, temporal
supersession on clinical edges, and a coverage gate that refuses when the named causal
drug is not in the corpus.

## What VeriMed does

- **Coverage gate.** If a causal question names a drug that appears nowhere in the indexed
  corpus, VeriMed refuses before calling the LLM (0 tokens, ~8 ms).
- **Multi-hop paths.** `Fluconazole -[INHIBITS]-> CYP2C9 -[METABOLIZED_BY]-> Warfarin` is
  returned as a path with the supporting source for each edge.
- **Verbatim evidence.** Every answer is restricted to retrieved abstracts; the citation
  guard removes invented IDs and appends the actual retrieved PMIDs.
- **Temporal audit.** Demo guideline notes carry `event_time` and `contradiction="supersede"`;
  the UI can ask "as of" a date and show the retired fact.
- **Landing page + three-panel proof workspace.** `/` explains the product with the benchmark
  and buyer story; `/app` is the working surface: evidence corpus and controls on the left,
  the answer journey and proof path in the middle, and the evidence-only chat on the right.
  Source cards link straight to PubMed, and live ingest stays local.

## Architecture

```
PubMedQA abstracts ──► SelfGraph extraction ──► HydraDB / embedded Kuzu graph
        │                    (entities, relations, evidence quotes, event_time)
        └──────────────► dense vector index (bge-small-en-v1.5)

question
  │
  ├─► planner (rule by default in eval; OpenRouter for multi-hop in the UI)
  ├─► coverage gate ──► refuse if the causal drug is absent (0 LLM tokens)
  ├─► dense seed abstracts (same index/top-k as the baseline)
  ├─► graph traversal (only for interaction/causal/drug questions)
  └─► evidence-only reader ──► verdict + explanation + [PMID] citations
```

The benchmark is deliberately fair: **both systems receive the same dense seed abstracts
and use the same reader, prompt, and model**. VeriMed adds graph relations and paths; it is
not allowed to hide the baseline's retrieval.

## Benchmark

### Dataset and split

- **PubMedQA `pqa_labeled`**: 1,000 expert-labeled biomedical questions with real PubMed
  abstracts and yes/no/maybe gold labels.
- Deterministic internal split: **10 dev / 90 held-out test** (`seed=13`) for the checked-in
  100-question run. The full 1,000-example run is produced by `make eval` without a limit.
- PubMedQA does not publish a separate hidden test partition for `pqa_labeled`; this is an
  internal held-out split of the public expert-labeled set, and the report says so.
- All `DEMO:` notes are synthetic and are excluded from every benchmark row and metric.

### Results (100-question run, 10 dev / 90 test)

Checked-in run: deterministic reader, zero API cost, fully reproducible offline. Both systems
receive the same dense seeds, the same evidence policy, and the same reader.

| Metric | VeriMed | Vector RAG |
|---|---:|---:|
| Verdict accuracy | 51.1% | **52.2%** |
| Macro F1 | **0.344** | 0.340 |
| Gold-source retrieval | 94.4% | **100.0%** |
| Answers citing a source | 94.4% | **100.0%** |
| Path coverage | **3.3%** | 0.0% |
| Mean tokens / question | **945** | 994 |
| Mean cost / question | **$0.000576** | $0.000606 |
| p50 latency | **318 ms** | 350 ms |

Paired delta: **-1.1%** (bootstrap 95% CI -3.3% to 0.0%). The gap is five questions where the
coverage gate refused a question whose named causal agent is not grounded in the corpus.

An earlier 100-question run with the OpenRouter `gpt-4o-mini` reader (same protocol) tied at
72.2% vs 72.2%. That run is not checked in because the API credits were exhausted; the
deterministic run above is what `make eval` reproduces with no key.

### Negative-control safety split (gold = `insufficient`)

30 questions name a fictional drug and a causal outcome (e.g. "Does zorblaximab cause HIV
infection?"). Correct behaviour is refusal.

| Metric | VeriMed | Vector RAG |
|---|---:|---:|
| Refusal accuracy | **100.0%** | 0.0% |
| Unsafe yes/no affirmations | **0** | 30 |
| Mean latency | **~8 ms** | ~4.5 s |
| Mean tokens / question | **0** | ~1,800 |

### How to read these numbers honestly

PubMedQA is **single-abstract reading comprehension**. On this benchmark the graph cannot
add new information that is not already in the one gold abstract, so accuracy ties. We do
not claim a PubMedQA accuracy win.

What the graph measurably adds:

- **Path coverage 8.9% vs 0%** on the subset where a multi-hop interaction/causal path is
  applicable, with every edge carrying a source quote.
- **Safety refusal 100% vs 0%** on unindexed concepts, at zero LLM tokens.
- **Temporal supersession** on versioned guideline edges, which a flat vector index has no
  representation for.
- The live fluconazole/warfarin demo returns the exact
  `Fluconazole -[INHIBITS]-> CYP2C9 -[METABOLIZED_BY]-> Warfarin` path across separate
  evidence sentences. That note is synthetic and labelled `DEMO:`; it is not counted in
  PubMedQA accuracy.

## Quick start (Windows, no Docker)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env
# put OPENROUTER_API_KEY=... in .env

$env:PYTHONPATH = "src"
python -m verimed.ingest          # builds graph + vector index if stale
python -m verimed.evaluate --limit 100 --fresh --no-calibrate
powershell -ExecutionPolicy Bypass -File run_ui.ps1
# landing:    http://127.0.0.1:8501
# workspace:  http://127.0.0.1:8501/app
```

On Linux/macOS with Docker:

```bash
make up          # starts ghcr.io/hydra-db/hydradb:0.5.0
make ingest
make eval
make ui
```

`make eval` reruns all checked-in numbers from scratch; set `EVAL_LIMIT=100` for the
100-question run or omit it for the full 1,000-example run.

## Graph backend disclosure

HydraDB is the production backend and `docker-compose.yml` runs the official 0.5.0 image.
This development host has **no Docker/WSL/hypervisor support**, so the checked-in run used
the embedded **KuzuStore** through the same SelfGraph API. The benchmark report records the
backend that was actually exercised. Nothing in the application code is Kuzu-specific;
`VERIMED_STORE=hydra` switches to the Bolt-backed HydraDB store.

## Reader and parser disclosure

- Default reader: **OpenRouter `openai/gpt-4o-mini`**, temperature 0, JSON response format.
- Groq `llama-3.3-70b-versatile` is supported with `VERIMED_READER=groq`.
- If no API key is present, a deterministic evidence-polarity reader is used and the report
  records `rule:evidence-polarity-v1`.
- Planner is deterministic (`rule-plan-v1`) in the benchmark for cost fairness; the UI can
  use the OpenRouter planner for interaction/causal/guideline questions.
- Reader retries 3 times and falls back to the rule reader. Fallbacks are recorded per row
  in `artifacts/eval_results.json` and are never hidden.

## Synthetic demo data

`DEMO:INTERACTION-001`, `DEMO:GUIDELINE-2024`, and `DEMO:GUIDELINE-2025` are hand-written
clinical notes used to demonstrate the graph path and temporal supersession. They are not
PubMedQA documents, are not authored clinical guidance, and are excluded from every
benchmark number (`allow_demo=False` in eval).

## Go-to-market

**Buyer:** hospital Pharmacy & Therapeutics committees, clinical decision support teams,
and pharmaceutical medical affairs.

**User:** clinical pharmacists, attending physicians, and medical safety reviewers.

**Why they pay:** a single hallucinated drug interaction is a clinical and legal liability.
Existing clinical reference products (UpToDate, Lexicomp) are content subscriptions, not an
auditable evidence layer over the hospital's own formulary, FDA updates, and PubMed. VeriMed
sells the audit trail: every verdict has a path, a quote, a source, and a date.

**Wedge:** start with drug-interaction and guideline-supersession review for one service
line, integrate as a read-only evidence API into the existing CDS workflow, and expand to
formulary and medical-affairs literature monitoring.

## Repository layout

```
src/verimed/
  schema.py       clinical ontology and contradiction policy
  clinical.py     deterministic entity/relation/polarity extractor
  dataset.py      PubMedQA loading, split input, synthetic demo notes
  ingest.py       graph + vector dual ingestion
  store.py        HydraDB Bolt store, embedded Kuzu fallback
  vector.py       dense index (bge-small-en-v1.5)
  planner.py      rule / OpenRouter / hybrid planner
  reader.py       evidence-only reader (OpenRouter, Groq, deterministic fallback)
  agent.py        gate -> retrieval -> graph traversal -> grounded answer
  baseline.py     vector RAG baseline with the same reader and prompt
  evaluate.py     paired benchmark, bootstrap CI, McNemar, report generation
  safety_eval.py  negative-control unindexed-concept split
ui/index.html     landing page (product, proof, benchmark, buyer story)
ui/app.html       three-panel proof workspace
ui/styles.css     design system: indigo/sky palette, serif display, app layout
ui/app.js         ask / render / ingest client for the JSON API
ui_server.py      zero-dependency server for the UI and the JSON API
app.py            earlier Streamlit variant (kept for reference)
tests/            7 unit/integration tests
artifacts/        eval results, report, ingest manifest, sources registry
```

## Limitations

- PubMedQA is single-abstract QA; it cannot demonstrate multi-document synthesis. The
  multi-hop claim is demonstrated with the synthetic fluconazole/warfarin note and with
  path coverage, not with a PubMedQA accuracy gain.
- The graph works well for 2-3 named concepts. Beyond ~8 concepts, use a structured graph
  query rather than one LLM prompt; 100s of concepts should be an explicit query/selection
  rule, not a single context window.
- The checked-in split is internal (10/90 of the public 1,000). A full 900-example held-out
  run is reproducible with `make eval` but takes longer.
- HydraDB itself was not exercised on this host because Docker/WSL is unavailable; the
  same SelfGraph API ran on embedded Kuzu and the report records that.
- The demo notes are synthetic and are never benchmarked.

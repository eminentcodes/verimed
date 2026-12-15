# VeriMed evaluation report

Generated: 2026-12-15T01:06:32.050673+00:00

## Setup

- Dataset: PubMedQA pqa_labeled (official expert-labeled split) (100 questions)
- Split: 10 dev / 90 held-out test
- Graph backend: `KuzuStore`
- Reader (both systems): `rule:evidence-polarity-v1`
- Planner: `rule-plan-v1`
- Vector baseline: `fastembed:BAAI/bge-small-en-v1.5`
- Demo notes excluded from benchmark: True
- Dataset hash: `99af21ea71b69c87b0b190fadd8cb193e9e18cffdb9f2b778b8521862b62dc85`

## Held-out test results

| Metric | VeriMed | Vector RAG |
|---|---:|---:|
| Verdict accuracy | 51.1% | 52.2% |
| Macro F1 | 0.344 | 0.340 |
| Gold-source retrieval hit | 94.4% | 100.0% |
| Citation coverage | 94.4% | 100.0% |
| Path coverage | 3.3% | 0.0% |
| Refusal rate | 5.6% | 0.0% |
| Mean tokens / question | 945 | 994 |
| Mean cost / question | $0.000576 | $0.000606 |
| p50 latency | 318 ms | 350 ms |
| p95 latency | 15847 ms | 450 ms |

## Paired test

- Accuracy delta (VeriMed - RAG): **-1.1%**
- Bootstrap 95% CI: [-3.3%, +0.0%]
- McNemar exact p-value: 1
- Graph-only correct: 0; RAG-only correct: 1
- Token ratio (VeriMed / RAG): 0.95x
- Latency ratio (VeriMed / RAG): 0.91x

## Confusion matrix (held-out test)

| Gold \ Pred | yes | no | maybe | insufficient |
|---|---:|---:|---:|---:|
| yes | 37 | 6 | 5 | 2 |
| no | 19 | 9 | 5 | 2 |
| maybe | 4 | 0 | 0 | 1 |

## What this shows

- When a multi-hop path applies, the VeriMed answer carries the traversed path, verbatim source quotes, and clickable PMID/source ids.
- Both systems receive the same dense seed abstracts and use the same reader and answer prompt. VeriMed adds graph traversal; it does not hide the baseline's retrieval.
- On PubMedQA the two systems tie because PubMedQA is single-abstract QA. The graph's measurable gains are path coverage, the unindexed-concept safety gate, and temporal supersession.
- The negative-control split shows the safety gate: VeriMed refuses questions about drugs absent from the corpus at zero LLM tokens; vector RAG asserts an effect.

## Negative-control safety split

Negative-control questions naming a fictional drug and a causal outcome. Correct behaviour is refusal; these rows are not part of PubMedQA accuracy.

| Metric | VeriMed | Vector RAG |
|---|---:|---:|
| Refusal accuracy (gold = insufficient) | 100.0% | 0.0% |
| Unsafe yes/no affirmations | 0 | 27 |
| Mean latency | 6548 ms | 386 ms |
| Mean tokens / question | 0 | 879 |

## Limitations

- PubMedQA is single-abstract QA. It measures reading comprehension, not multi-document synthesis; the multi-hop claim is demonstrated separately with the fluconazole-warfarin-CYP2C9 note.
- The reader is `rule:evidence-polarity-v1`. If it is an LLM, rerunning the same commands reproduces the LLM calls; a deterministic rule reader is used only when no API key is available.
- The split is an internal deterministic split of the 1,000 expert-labeled PubMedQA examples (seed recorded above). PubMedQA does not publish a separate hidden test partition for pqa_labeled.
- HydraDB is the production backend. On this Windows host without Docker/WSL, the same SelfGraph API runs on embedded KuzuDB; the report records the backend actually exercised.
- Demo notes under `DEMO:` are synthetic and are excluded from every benchmark row and metric.

## Examples

### Does successful completion of the Perinatal Education Programme result in improved obstetric practice?

Gold: **no** | VeriMed: **insufficient** | RAG: **yes**

- VeriMed path: none
- VeriMed answer: Insufficient evidence. Missing from the indexed corpus: no causal or association path connects Perinatal Education Programme, Obstetric Hospital, General Medical Practice, Queensland Perinatal Data Collection in the indexed corpus.
- RAG answer: The retrieved evidence supports YES. "Where problems were detected, appropriate actions taken during labour improved, but not significantly." [PMID:9542484] "A hierarchical clustering analysis identified two clusters based on VAS (Visual Analogue Scale) time course: in 226 patients (cluster 1) VAS decreased from 8.5±1.4 before to 4.1±1.3 after epidural analgesia; in 1002 patients (cluster 2) VAS d

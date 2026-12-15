from __future__ import annotations

import asyncio
import html
import json
import math
import os
import sys
from datetime import date
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_PEM = ROOT / "data" / "raw" / "windows-roots.pem"
if _PEM.exists():
    os.environ.setdefault("SSL_CERT_FILE", str(_PEM))
    os.environ.setdefault("REQUESTS_CA_BUNDLE", str(_PEM))

from verimed.agent import VeriMedAgent  # noqa: E402
from verimed.clinical import ClinicalExtractor  # noqa: E402
from verimed.config import INGEST_MANIFEST, settings  # noqa: E402
from verimed.ingest import load_lexicon  # noqa: E402
from verimed.sources import SourceRegistry  # noqa: E402
from verimed.store import graph_counts, open_graph  # noqa: E402
from verimed.vector import VectorIndex  # noqa: E402


st.set_page_config(
    page_title="VeriMed - clinical answers with proof",
    page_icon="+",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1500px;}
      [data-testid="stSidebar"] {background: #0f172a;}
      [data-testid="stSidebar"] * {color: #e2e8f0;}
      [data-testid="stSidebar"] .stButton button {background: #2563eb; color: white; border: 0;}
      [data-testid="stSidebar"] .stTextInput input,
      [data-testid="stSidebar"] .stTextArea textarea {color: #0f172a;}
      .vm-kicker {font-size: .72rem; letter-spacing: .16em; text-transform: uppercase;
                  color: #64748b; font-weight: 700;}
      .vm-title {font-size: 2rem; line-height: 1.05; font-weight: 800; color: #0f172a;
                 margin: .1rem 0 .3rem;}
      .vm-sub {color: #475569; font-size: .95rem; margin-bottom: 1rem;}
      .vm-answer {border: 1px solid #dbe3ee; border-left: 5px solid #2563eb;
                  background: #f8fafc; border-radius: 10px; padding: 1rem 1.1rem;
                  color: #0f172a; font-size: 1.02rem; line-height: 1.55;}
      .vm-verdict {display: inline-block; padding: .22rem .62rem; border-radius: 999px;
                   font-size: .72rem; font-weight: 800; letter-spacing: .08em;
                   text-transform: uppercase; margin-bottom: .55rem;}
      .vm-yes {background: #dcfce7; color: #166534;}
      .vm-no {background: #fee2e2; color: #991b1b;}
      .vm-maybe {background: #fef3c7; color: #92400e;}
      .vm-insufficient {background: #e2e8f0; color: #334155;}
      .vm-step {display: flex; gap: .6rem; align-items: flex-start; padding: .5rem .65rem;
                border: 1px solid #e2e8f0; border-radius: 8px; margin-bottom: .4rem;
                background: white;}
      .vm-dot {width: .62rem; height: .62rem; border-radius: 50%; margin-top: .3rem; flex: 0 0 auto;}
      .vm-pass {background: #16a34a;} .vm-warn {background: #d97706;}
      .vm-step b {font-size: .86rem; color: #0f172a;} .vm-step span {font-size: .78rem; color: #64748b;}
      .vm-card {border: 1px solid #e2e8f0; border-radius: 10px; padding: .8rem .9rem;
                margin-bottom: .55rem; background: white;}
      .vm-mono {font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: .78rem; color: #334155;}
      .vm-quote {border-left: 3px solid #93c5fd; padding-left: .7rem; color: #334155;
                 font-size: .9rem; line-height: 1.5;}
      .vm-badge {display:inline-block; background:#eff6ff; color:#1d4ed8; border-radius:6px;
                 padding:.1rem .4rem; font-size:.7rem; font-weight:700; margin-right:.3rem;}
      div[data-testid="stMetricValue"] {font-size: 1.15rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def runtime():
    cfg = settings()
    sources = SourceRegistry().load()
    vector = VectorIndex(cfg).load()
    extractor = ClinicalExtractor(extra_concepts=load_lexicon())
    return cfg, sources, vector, extractor


async def _health() -> dict:
    cfg, _, _, _ = runtime()
    handle = await open_graph(cfg)
    try:
        counts = await graph_counts(handle)
        return {
            "ok": True,
            "backend": handle.backend,
            "fallback_reason": handle.fallback_reason,
            **counts,
        }
    finally:
        await handle.graph.close()


async def _ask(question: str, as_of: str | None) -> dict:
    cfg, sources, vector, extractor = runtime()
    handle = await open_graph(cfg)
    try:
        agent = VeriMedAgent(handle.graph, extractor, sources, vector, cfg=cfg)
        result = await agent.answer(question, as_of=as_of)
        result["backend"] = handle.backend
        result["fallback_reason"] = handle.fallback_reason
        return result
    finally:
        await handle.graph.close()


async def _ingest(payload: dict) -> dict:
    cfg, sources, vector, extractor = runtime()
    handle = await open_graph(cfg)
    try:
        agent = VeriMedAgent(handle.graph, extractor, sources, vector, cfg=cfg)
        return await agent.ingest_text(payload)
    finally:
        await handle.graph.close()


def _manifest() -> dict:
    try:
        return json.loads(INGEST_MANIFEST.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _svg_graph(graph: dict) -> str:
    nodes = [n for n in (graph or {}).get("nodes", []) if n.get("kind") != "source"]
    edges = [e for e in (graph or {}).get("edges", []) if e.get("source") and e.get("target")]
    ids = {node["id"] for node in nodes[:26]}
    nodes = [node for node in nodes if node["id"] in ids][:26]
    edges = [edge for edge in edges if edge["source"] in ids and edge["target"] in ids]
    if not nodes:
        return "<div class='vm-card'>No graph path was returned for this question.</div>"

    width, height = 860, 470
    cx, cy = width / 2, height / 2 + 8
    radius = min(width, height) * 0.34
    positions: dict[str, tuple[float, float]] = {}
    for index, node in enumerate(nodes):
        angle = -math.pi / 2 + 2 * math.pi * index / max(1, len(nodes))
        positions[node["id"]] = (cx + radius * math.cos(angle), cy + radius * math.sin(angle))
    if len(nodes) == 1:
        positions[nodes[0]["id"]] = (cx, cy)

    colors = {
        "Drug": "#2563eb", "Enzyme": "#7c3aed", "Condition": "#059669",
        "Outcome": "#d97706", "Biomarker": "#db2777", "Guideline": "#0891b2",
        "Intervention": "#4f46e5", "Concept": "#64748b",
    }
    parts = [
        f"<svg viewBox='0 0 {width} {height}' width='100%' height='470' "
        "xmlns='http://www.w3.org/2000/svg' style='background:#fff;border:1px solid #e2e8f0;border-radius:10px'>",
        "<defs><marker id='arrow' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='6' "
        "markerHeight='6' orient='auto-start-reverse'><path d='M 0 0 L 10 5 L 0 10 z' "
        "fill='#94a3b8'/></marker></defs>",
    ]
    for index, edge in enumerate(edges):
        x1, y1 = positions[edge["source"]]
        x2, y2 = positions[edge["target"]]
        parts.append(
            f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' "
            "stroke='#94a3b8' stroke-width='2' marker-end='url(#arrow)'/>"
        )
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        label = html.escape(str(edge.get("label", ""))[:20])
        offset = 14 if index % 2 == 0 else -10
        parts.append(
            f"<rect x='{mx - 42:.1f}' y='{my + offset - 9:.1f}' width='84' height='17' "
            "rx='4' fill='#f8fafc' stroke='#e2e8f0'/>"
            f"<text x='{mx:.1f}' y='{my + offset + 3:.1f}' text-anchor='middle' "
            "font-family='ui-monospace,monospace' font-size='9.5' fill='#475569'>"
            f"{label}</text>"
        )
    for node in nodes:
        x, y = positions[node["id"]]
        kind = str(node.get("type", "Concept"))
        color = colors.get(kind, "#64748b")
        label = html.escape(str(node.get("label", node["id"]))[:22])
        detail = html.escape(kind)
        parts.append(
            f"<circle cx='{x:.1f}' cy='{y:.1f}' r='27' fill='{color}' opacity='0.14' "
            f"stroke='{color}' stroke-width='2'/>"
            f"<text x='{x:.1f}' y='{y + 4:.1f}' text-anchor='middle' font-size='10' "
            f"font-weight='700' fill='{color}'>{html.escape(kind[:3].upper())}</text>"
            f"<text x='{x:.1f}' y='{y + 44:.1f}' text-anchor='middle' font-size='11.5' "
            "font-weight='700' fill='#0f172a'>" f"{label}</text>"
            f"<text x='{x:.1f}' y='{y + 57:.1f}' text-anchor='middle' font-size='9' "
            f"fill='#64748b'>{detail}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def _verdict_class(verdict: str) -> str:
    return {"yes": "vm-yes", "no": "vm-no", "maybe": "vm-maybe"}.get(
        str(verdict).lower(), "vm-insufficient"
    )


def _render_result(result: dict) -> None:
    verdict = str(result.get("verdict", "insufficient"))
    st.markdown(
        f"<div class='vm-answer'><span class='vm-verdict {_verdict_class(verdict)}'>"
        f"{html.escape(verdict)}</span><br>{html.escape(result.get('answer', ''))}</div>",
        unsafe_allow_html=True,
    )
    meta = (
        f"backend `{result.get('backend', 'unknown')}` &nbsp;|&nbsp; "
        f"reader `{result.get('reader', 'unknown')}` &nbsp;|&nbsp; "
        f"{result.get('latency_ms', 0):.0f} ms &nbsp;|&nbsp; "
        f"{result.get('usage', {}).get('total_tokens', 0)} tokens &nbsp;|&nbsp; "
        f"confidence {result.get('confidence', 0):.2f}"
    )
    st.markdown(f"<div class='vm-mono'>{meta}</div>", unsafe_allow_html=True)
    st.write("")
    for step in result.get("steps", []):
        state = "vm-pass" if step.get("status") == "pass" else "vm-warn"
        st.markdown(
            f"<div class='vm-step'><div class='vm-dot {state}'></div><div>"
            f"<b>{html.escape(str(step.get('name', '')))}</b> "
            f"<span>({float(step.get('ms', 0) or 0):.0f} ms)</span><br>"
            f"<span>{html.escape(str(step.get('detail', '')))}</span></div></div>",
            unsafe_allow_html=True,
        )


def _render_inspector(result: dict) -> None:
    tabs = st.tabs(["Graph pathway", "Source passages", "Temporal audit"])
    with tabs[0]:
        paths = result.get("paths", [])
        if paths:
            for path in paths[:4]:
                st.markdown(
                    f"<div class='vm-card'><span class='vm-badge'>PATH</span>"
                    f"<span class='vm-mono'>{html.escape(str(path.get('text', '')))}</span></div>",
                    unsafe_allow_html=True,
                )
        components.html(_svg_graph(result.get("graph", {})), height=500, scrolling=False)
        seeds = result.get("seed_debug", {})
        if seeds.get("missing"):
            st.caption("Unresolved terms: " + ", ".join(seeds["missing"]))
    with tabs[1]:
        sources = result.get("sources", [])
        if not sources:
            st.info("No source passage was retrieved. This is the intended refusal state, not a guess.")
        for source in sources[:8]:
            badge = "DEMO" if source.get("demo") else "CITED" if source.get("cited") else "SUPPORT"
            st.markdown(
                f"<div class='vm-card'><span class='vm-badge'>{badge}</span>"
                f"<b>{html.escape(str(source.get('display_id', source.get('source_id', ''))))}</b>"
                f"<div class='vm-mono'>{html.escape(str(source.get('title', '')))}"
                f" &middot; score {source.get('score', 0)}</div>"
                f"<div class='vm-quote'>{html.escape(str(source.get('quote', '')))}</div>"
                f"<div class='vm-mono' style='margin-top:.45rem'>{html.escape(str(source.get('snippet', '')))}</div>"
                "</div>",
                unsafe_allow_html=True,
            )
    with tabs[2]:
        temporal = result.get("temporal", {}) or {}
        st.markdown(
            f"**Evidence cutoff:** `{temporal.get('as_of') or 'today'}` &nbsp;&middot;&nbsp; "
            f"**superseded facts in slice:** `{len(temporal.get('superseded', []))}`"
        )
        for item in temporal.get("superseded", []):
            st.warning(
                f"RETIRED: {item.get('relation')}\n\n"
                f"invalidated_at: {item.get('invalidated_at')}\n\n{item.get('quote', '')}"
            )
        if not temporal.get("superseded"):
            st.info("No retired relation appears in this retrieved slice.")
        if temporal.get("note"):
            st.caption(str(temporal["note"]))
        st.markdown(
            "<div class='vm-card'><b>Try the temporal replay</b><br>"
            "Pick a cutoff before <code>2025-02-01</code> and ask about anticoagulation. "
            "The 2025 guideline is hidden from the graph, while older evidence remains queryable."
            "</div>",
            unsafe_allow_html=True,
        )


def _sidebar() -> str | None:
    cfg, _, _, _ = runtime()
    with st.sidebar:
        st.markdown(
            "<div class='vm-kicker'>VeriMed</div>"
            "<div style='font-size:1.3rem;font-weight:800;line-height:1.15'>Clinical answers<br>with verifiable proof.</div>",
            unsafe_allow_html=True,
        )
        st.caption("HydraDB + SelfGraph - PubMedQA")
        st.divider()
        try:
            health = _health_cached()
            if health.get("ok"):
                backend = health.get("backend", "unknown")
                label = "HydraDB connected" if backend == "HydraDBStore" else "Embedded graph active"
                st.success(f"{label}\n\n`{backend}`")
                if backend != "HydraDBStore":
                    st.warning(
                        "HydraDB server not detected on this machine. The same SelfGraph API "
                        "is running on embedded KuzuDB; the eval report records this backend."
                    )
                st.caption(
                    f"nodes {health.get('nodes', '?')}  |  edges {health.get('edges', '?')}"
                )
        except Exception as exc:
            st.error(f"Graph health check failed: {exc}")

        manifest = _manifest()
        if manifest:
            st.caption(
                f"Corpus: {manifest.get('documents', 0)} abstracts, "
                f"{manifest.get('extracted_relations', 0)} extracted relations, "
                f"{manifest.get('vector', {}).get('backend', 'vector')} baseline."
            )
            if not manifest.get("completed"):
                st.info("Ingest is still running.")
        st.divider()
        use_as_of = st.checkbox("Historical evidence cutoff", value=False)
        as_of = None
        if use_as_of:
            chosen = st.date_input("Answer as of", value=date(2024, 12, 31))
            as_of = chosen.isoformat()
        st.caption(f"Reader: `{cfg.reader}`  -  Groq key: {'set' if cfg.groq_api_key else 'not set'}")
        st.divider()
        st.markdown("**Live literature ingest**")
        with st.form("ingest", clear_on_submit=False):
            source_id = st.text_input("Source ID", value="LIVE:NOTE-001")
            event_time = st.date_input("Evidence date", value=date.today())
            title = st.text_input("Title", value="Clinician note")
            text = st.text_area(
                "Abstract or note",
                height=150,
                placeholder="Paste a new abstract. It becomes queryable with a graph path immediately.",
            )
            submitted = st.form_submit_button("Ingest into graph", use_container_width=True)
        if submitted:
            if not text.strip():
                st.error("Paste text before ingesting.")
            else:
                try:
                    with st.spinner("Extracting entities and writing graph facts..."):
                        info = asyncio.run(
                            _ingest(
                                {
                                    "source_id": source_id.strip(),
                                    "title": title.strip() or source_id.strip(),
                                    "event_time": event_time.isoformat(),
                                    "text": text.strip(),
                                    "replace": True,
                                }
                            )
                        )
                    st.success(
                        f"Ingested {info['entities']} entities and {info['relations']} relations."
                    )
                    st.cache_data.clear()
                except Exception as exc:
                    st.error(f"Ingest failed: {exc}")
        st.divider()
        st.caption("Every answer is constrained to retrieved graph facts and verbatim passages.")
    return as_of


@st.cache_data(ttl=20, show_spinner=False)
def _health_cached() -> dict:
    return asyncio.run(_health())


def main() -> None:
    as_of = _sidebar()
    st.markdown(
        "<div class='vm-kicker'>Auditable clinical reasoning</div>"
        "<div class='vm-title'>VeriMed proves how the evidence connects.</div>"
        "<div class='vm-sub'>Ask a question. The left panel answers; the right panel shows the "
        "HydraDB path, the exact PubMed sentences, and what time has retired.</div>",
        unsafe_allow_html=True,
    )

    if "turns" not in st.session_state:
        st.session_state.turns = []
    if "draft" not in st.session_state:
        st.session_state.draft = ""

    left, right = st.columns([1.0, 1.05], gap="large")
    with left:
        st.markdown("### Clinical reasoning")
        sample = st.selectbox(
            "Load a demo question",
            [
                "",
                "Does fluconazole interact with warfarin via CYP2C9?",
                "Does apixaban reduce major bleeding compared with warfarin?",
                "Does zorblaximab improve outcomes in sepsis?",
            ],
            index=0,
        )
        if sample:
            st.session_state.draft = sample
        with st.form("ask", clear_on_submit=False):
            question = st.text_input(
                "Question",
                value=st.session_state.draft,
                placeholder="Does fluconazole interact with warfarin via CYP2C9?",
            )
            asked = st.form_submit_button("Ask VeriMed", use_container_width=True, type="primary")
        if asked and question.strip():
            with st.spinner("Traversing graph, grounding evidence, synthesizing answer..."):
                try:
                    result = asyncio.run(_ask(question.strip(), as_of))
                    st.session_state.turns.insert(0, {"question": question.strip(), "result": result})
                except Exception as exc:
                    st.error(f"Query failed: {exc}")
        if not st.session_state.turns:
            st.info(
                "Start with the fluconazole / warfarin demo. It crosses two documents: one says "
                "fluconazole inhibits CYP2C9, the other says warfarin is metabolized by CYP2C9."
            )
        for turn in st.session_state.turns[:4]:
            st.markdown(f"**Q. {html.escape(turn['question'])}**")
            _render_result(turn["result"])
            st.divider()

    with right:
        st.markdown("### Live proof inspector")
        if st.session_state.turns:
            _render_inspector(st.session_state.turns[0]["result"])
        else:
            st.markdown(
                "<div class='vm-card' style='padding:2rem;text-align:center;color:#64748b'>"
                "<div style='font-size:2rem'>&#9678;</div>"
                "<b>No answer selected yet.</b><br>"
                "Ask a question to see nodes, edges, PMIDs and retired facts here."
                "</div>",
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()

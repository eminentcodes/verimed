from __future__ import annotations

import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_PEM = ROOT / "data" / "raw" / "windows-roots.pem"
if _PEM.exists():
    import os

    os.environ.setdefault("SSL_CERT_FILE", str(_PEM))
    os.environ.setdefault("REQUESTS_CA_BUNDLE", str(_PEM))

from verimed.agent import VeriMedAgent  # noqa: E402
from verimed.clinical import ClinicalExtractor  # noqa: E402
from verimed.config import INGEST_MANIFEST, settings  # noqa: E402
from verimed.ingest import load_lexicon  # noqa: E402
from verimed.sources import SourceRegistry  # noqa: E402
from verimed.store import graph_counts, open_graph  # noqa: E402
from verimed.vector import VectorIndex  # noqa: E402


HOST = "127.0.0.1"
PORT = 8501
_LOCK = threading.Lock()
_RUNTIME = None


def runtime():
    global _RUNTIME
    if _RUNTIME is None:
        cfg = settings()
        _RUNTIME = (
            cfg,
            SourceRegistry().load(),
            VectorIndex(cfg).load(),
            ClinicalExtractor(extra_concepts=load_lexicon()),
        )
    return _RUNTIME


def manifest() -> dict:
    try:
        return json.loads(INGEST_MANIFEST.read_text(encoding="utf-8"))
    except Exception:
        return {}


async def _health() -> dict:
    cfg, _, _, _ = runtime()
    payload = {
        "ok": False,
        "manifest": manifest(),
        "reader": cfg.reader,
        "planner": cfg.planner,
    }
    try:
        handle = await open_graph(cfg)
        try:
            payload.update(
                {
                    "ok": True,
                    "backend": handle.backend,
                    "fallback_reason": handle.fallback_reason,
                    **(await graph_counts(handle)),
                }
            )
        finally:
            await handle.graph.close()
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
    return payload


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


def post_ask(payload: dict) -> dict:
    with _LOCK:
        return asyncio.run(_ask(str(payload.get("question", "")).strip(), payload.get("as_of")))


def post_ingest(payload: dict) -> dict:
    with _LOCK:
        return asyncio.run(_ingest(payload))


def get_health() -> dict:
    with _LOCK:
        return asyncio.run(_health())


class Handler(BaseHTTPRequestHandler):
    server_version = "VeriMedUI/0.1"

    def log_message(self, fmt: str, *args) -> None:
        print(f"[ui] {self.address_string()} {fmt % args}")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(
            status,
            json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/health":
            self._json(200, get_health())
            return
        self._static(path)

    _TYPES = {
        ".html": "text/html; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".webp": "image/webp",
        ".ico": "image/x-icon",
        ".woff2": "font/woff2",
    }

    def _static(self, path: str) -> None:
        if path in {"", "/", "/index.html"}:
            rel = "index.html"
        elif path in {"/app", "/app/"}:
            rel = "app.html"
        else:
            rel = path.lstrip("/")
        ui_root = (ROOT / "ui").resolve()
        target = (ui_root / rel).resolve()
        if not str(target).startswith(str(ui_root)) or not target.is_file():
            self._json(404, {"error": "not found"})
            return
        body = target.read_bytes()
        self._send(200, body, self._TYPES.get(target.suffix.lower(), "application/octet-stream"))

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if path == "/api/ask":
                question = str(payload.get("question", "")).strip()
                if not question:
                    self._json(400, {"error": "question is required"})
                    return
                self._json(200, post_ask(payload))
            elif path == "/api/ingest":
                if not str(payload.get("text", "")).strip():
                    self._json(400, {"error": "text is required"})
                    return
                payload.setdefault("source_id", "LIVE:NOTE-001")
                payload.setdefault("title", payload["source_id"])
                payload["replace"] = True
                self._json(200, post_ingest(payload))
            else:
                self._json(404, {"error": "not found"})
        except Exception as exc:
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VeriMed - clinical answers with proof</title>
<style>
:root{
  --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --panel:#ffffff;
  --blue:#2563eb; --green:#16a34a; --amber:#d97706; --red:#dc2626;
  --sidebar:#0b1222; --sidebar-ink:#dbe5f3;
}
*{box-sizing:border-box}
body{margin:0;font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;
     color:var(--ink);background:#f5f7fb;}
.app{display:grid;grid-template-columns:290px minmax(0,1fr);min-height:100vh}
.sidebar{background:var(--sidebar);color:var(--sidebar-ink);padding:24px 20px;position:sticky;top:0;
         height:100vh;overflow:auto}
.brand{font-size:1.35rem;font-weight:800;line-height:1.15;margin:2px 0 4px}
.kicker{font-size:.68rem;letter-spacing:.17em;text-transform:uppercase;color:#8ea3c2;font-weight:700}
.tagline{font-size:.78rem;color:#93a8c6;line-height:1.45;margin-bottom:18px}
.health{border:1px solid #22314d;background:#0f1b31;border-radius:10px;padding:11px 12px;
        font-size:.76rem;line-height:1.5;margin-bottom:10px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:7px;background:#64748b}
.dot.good{background:#22c55e}.dot.warn{background:#f59e0b}.dot.bad{background:#ef4444}
.side-note{font-size:.7rem;color:#8ea3c2;line-height:1.45;margin:8px 0}
.side-section{border-top:1px solid #22314d;margin-top:16px;padding-top:16px}
.side-section h3{margin:0 0 10px;font-size:.76rem;letter-spacing:.08em;text-transform:uppercase;color:#a9bdd8}
label{display:block;font-size:.7rem;color:#a9bdd8;margin:8px 0 4px}
input,textarea,select{width:100%;border:1px solid #2b3b59;background:#111d33;color:#e6eefb;border-radius:7px;
                      padding:8px 9px;font:inherit;font-size:.78rem;outline:none}
input:focus,textarea:focus,select:focus{border-color:#3b82f6}
textarea{resize:vertical}
button{border:0;border-radius:8px;padding:9px 13px;font:inherit;font-weight:700;font-size:.8rem;cursor:pointer}
.primary{background:var(--blue);color:white}.primary:hover{background:#1d4ed8}
.side-btn{width:100%;margin-top:10px;background:#2563eb;color:white}
.ghost{background:#24344f;color:#dbe5f3}
main{padding:26px 30px 40px;min-width:0}
.hero h1{font-size:2rem;line-height:1.07;margin:2px 0 6px;letter-spacing:-.025em}
.hero p{color:#475569;margin:0 0 18px;font-size:.93rem}
.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:22px;align-items:start}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px}
.card-head{padding:14px 16px;border-bottom:1px solid var(--line);display:flex;align-items:center;
           justify-content:space-between;gap:10px}
.card-head h2{font-size:.98rem;margin:0}
.card-body{padding:15px 16px}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px}
.chip{border:1px solid #cbd5e1;background:#f8fafc;color:#334155;border-radius:999px;
      padding:4px 9px;font-size:.68rem;cursor:pointer}
.chip:hover{border-color:#93c5fd;background:#eff6ff;color:#1d4ed8}
.ask-row{display:flex;gap:8px}.ask-row textarea{min-height:64px;flex:1}
.ask-row button{flex:0 0 auto;align-self:stretch;padding:0 18px}
.muted{color:var(--muted);font-size:.76rem}
.hint{border:1px dashed #cbd5e1;border-radius:9px;padding:12px;color:#64748b;font-size:.8rem;
      line-height:1.5;margin-top:12px}
.answer{border:1px solid #dbe3ee;border-left:5px solid var(--blue);background:#f8fafc;
        border-radius:10px;padding:14px 15px;margin-top:14px;font-size:.94rem;line-height:1.55;
        white-space:pre-wrap}
.verdict{display:inline-block;padding:3px 9px;border-radius:999px;font-size:.66rem;font-weight:800;
         letter-spacing:.09em;text-transform:uppercase;margin-bottom:8px}
.v-yes{background:#dcfce7;color:#166534}.v-no{background:#fee2e2;color:#991b1b}
.v-maybe{background:#fef3c7;color:#92400e}.v-insufficient{background:#e2e8f0;color:#334155}
.v-guidance{background:#dbeafe;color:#1e40af}
.meta{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:.7rem;color:#475569;
      margin-top:8px;line-height:1.6}
.step{display:flex;gap:9px;align-items:flex-start;border:1px solid var(--line);border-radius:9px;
      padding:9px 10px;margin-top:7px;background:#fff}
.step .sd{width:8px;height:8px;border-radius:50%;margin-top:5px;flex:0 0 auto}
.step b{font-size:.78rem}.step span{display:block;font-size:.7rem;color:#64748b;line-height:1.4}
.tabs{display:flex;gap:4px;border-bottom:1px solid var(--line);padding:0 10px}
.tab{border:0;background:transparent;padding:11px 9px;font-size:.76rem;color:#64748b;
     border-bottom:2px solid transparent;border-radius:0;font-weight:700}
.tab.active{color:#1d4ed8;border-bottom-color:#2563eb}
.tabpane{display:none;padding:14px 16px}.tabpane.active{display:block}
.pathline{background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:9px 10px;
          font-family:ui-monospace,monospace;font-size:.72rem;line-height:1.5;margin-bottom:8px}
.srccard{border:1px solid var(--line);border-radius:9px;padding:11px 12px;margin-bottom:9px}
.badge{display:inline-block;background:#eff6ff;color:#1d4ed8;border-radius:5px;padding:2px 6px;
       font-size:.62rem;font-weight:800;margin-right:6px;letter-spacing:.05em}
.badge.demo{background:#fef3c7;color:#92400e}
.quote{border-left:3px solid #93c5fd;padding-left:10px;color:#334155;font-size:.8rem;line-height:1.5;
       margin-top:7px}
.snip{font-family:ui-monospace,monospace;font-size:.68rem;color:#64748b;line-height:1.5;margin-top:7px}
a.cite{color:#1d4ed8;font-weight:700;text-decoration:none;border-bottom:1px dotted #93c5fd}
a.cite:hover{border-bottom-style:solid}
.empty{text-align:center;color:#64748b;padding:45px 18px;line-height:1.6}
.empty .big{font-size:2rem}
.toast{border-radius:9px;padding:9px 11px;font-size:.75rem;line-height:1.45;margin-top:10px}
.toast.ok{background:#dcfce7;color:#166534}.toast.err{background:#fee2e2;color:#991b1b}
.toast.info{background:#e0f2fe;color:#075985}
.spinner{display:inline-block;width:13px;height:13px;border:2px solid #bfdbfe;border-top-color:#2563eb;
         border-radius:50%;animation:spin .8s linear infinite;vertical-align:-2px;margin-right:6px}
@keyframes spin{to{transform:rotate(360deg)}}
svg{width:100%;height:auto;display:block;background:#fff;border-radius:8px}
@media(max-width:1100px){.app{grid-template-columns:1fr}.sidebar{position:relative;height:auto}
  .grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="kicker">VeriMed</div>
    <div class="brand">Clinical answers<br>with verifiable proof.</div>
    <div class="tagline">HydraDB + SelfGraph over the PubMedQA expert corpus.</div>
    <div class="health" id="health"><span class="dot"></span> Checking graph...</div>
    <div class="side-note" id="corpus"></div>
    <div class="side-note" id="reader"></div>
    <div class="side-section">
      <h3>Historical cutoff</h3>
      <label><input type="checkbox" id="useCutoff" style="width:auto;margin-right:6px"> Answer as of a past date</label>
      <input type="date" id="asOf" value="2024-12-31" disabled>
      <div class="side-note">Live notes carry event times. Pick 2024-12-31 to hide the 2025 guideline.</div>
    </div>
    <div class="side-section">
      <h3>Live literature ingest</h3>
      <label>Source ID</label><input id="ingSource" value="LIVE:NOTE-001">
      <label>Evidence date</label><input type="date" id="ingDate" value="2026-12-13">
      <label>Title</label><input id="ingTitle" value="Clinician note">
      <label>Abstract or note</label><textarea id="ingText" rows="5" placeholder="Paste a new abstract. It becomes queryable with a proof path immediately."></textarea>
      <button class="side-btn" id="ingBtn">Ingest into graph</button>
      <div id="ingStatus"></div>
    </div>
    <div class="side-note" style="margin-top:16px">Every answer is constrained to retrieved graph facts and verbatim passages.</div>
  </aside>
  <main>
    <div class="hero">
      <div class="kicker">Auditable clinical reasoning</div>
      <h1>VeriMed proves how the evidence connects.</h1>
      <p>Ask a question. The left panel answers; the right panel shows the graph path, the exact PubMed sentences, and what time has retired.</p>
    </div>
    <div class="grid">
      <section class="card">
        <div class="card-head"><h2>Clinical reasoning</h2><span class="muted" id="askState"></span></div>
        <div class="card-body">
          <div class="chips">
            <button class="chip" data-q="Does fluconazole interact with warfarin via CYP2C9?">Fluconazole + warfarin</button>
            <button class="chip" data-q="Does apixaban reduce major bleeding compared with warfarin?">Apixaban vs warfarin</button>
            <button class="chip" data-q="Does zorblaximab improve outcomes in sepsis?">Unknown drug refusal</button>
          </div>
          <div class="ask-row">
            <textarea id="question" placeholder="Ask a clinical question...">Does fluconazole interact with warfarin via CYP2C9?</textarea>
            <button class="primary" id="askBtn">Ask VeriMed</button>
          </div>
          <div class="hint" id="emptyHint">Start with the fluconazole / warfarin demo. It crosses two documents: one says fluconazole inhibits CYP2C9, the other says warfarin is metabolized by CYP2C9.</div>
          <div id="answerArea"></div>
        </div>
      </section>
      <section class="card">
        <div class="card-head"><h2>Live proof inspector</h2><span class="muted" id="backendTag"></span></div>
        <div class="tabs">
          <button class="tab active" data-tab="graph">Graph pathway</button>
          <button class="tab" data-tab="sources">Source passages</button>
          <button class="tab" data-tab="temporal">Temporal audit</button>
        </div>
        <div class="tabpane active" id="pane-graph"><div class="empty"><div class="big">&#9678;</div><b>No answer selected yet.</b><br>Ask a question to see nodes and edges here.</div></div>
        <div class="tabpane" id="pane-sources"></div>
        <div class="tabpane" id="pane-temporal"></div>
      </section>
    </div>
  </main>
</div>
<script>
const $ = (id) => document.getElementById(id);
let last = null;

document.querySelectorAll('.tab').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.tabpane').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  $('pane-' + btn.dataset.tab).classList.add('active');
}));

document.querySelectorAll('.chip').forEach(btn => btn.addEventListener('click', () => {
  $('question').value = btn.dataset.q;
  $('question').focus();
}));

$('useCutoff').addEventListener('change', e => { $('asOf').disabled = !e.target.checked; });

async function refreshHealth(){
  const box = $('health');
  box.innerHTML = '<span class="dot"></span> Checking graph...';
  try{
    const h = await (await fetch('/api/health')).json();
    const m = h.manifest || {};
    if(h.ok){
      const hydra = h.backend === 'HydraDBStore';
      box.innerHTML = `<span class="dot good"></span><b>${hydra ? 'HydraDB connected' : 'Embedded graph active'}</b>
        <br><span style="color:#8ea3c2">${h.backend || 'unknown'} &middot; ${h.nodes ?? '?'} nodes &middot; ${h.edges ?? '?'} edges</span>`;
      if(!hydra) box.innerHTML += `<br><span style="color:#fbbf24">HydraDB server not detected. Same SelfGraph API is running on embedded KuzuDB; the report records this backend.</span>`;
    } else {
      box.innerHTML = `<span class="dot warn"></span><b>Graph is busy</b><br><span style="color:#fbbf24">${h.error || 'not ready'}</span>`;
    }
    $('corpus').textContent = m.documents ? `Corpus: ${m.documents} abstracts, ${m.extracted_relations || 0} extracted relations, ${(m.vector||{}).backend || 'vector'} baseline.` : '';
    $('reader').textContent = `Reader: ${h.reader || 'auto'} | Planner: ${h.planner || 'auto'}`;
    if(m.completed === false) $('corpus').textContent += ' Ingest still running.';
  }catch(e){
    box.innerHTML = `<span class="dot bad"></span><b>UI offline</b><br>${e}`;
  }
}

function esc(s){ return String(s ?? ''); }
function trunc(s,n){ s=String(s ?? ''); return s.length>n ? s.slice(0,n-1)+'...' : s; }
function verdictClass(v){ v=String(v||'').toLowerCase(); return ['yes','no','maybe','guidance'].includes(v) ? 'v-'+v : 'v-insufficient'; }

function renderAnswer(r){
  const area = $('answerArea');
  area.innerHTML = '';
  const wrap = document.createElement('div');
  wrap.className = 'answer';
  const v = document.createElement('span');
  v.className = 'verdict ' + verdictClass(r.verdict);
  v.textContent = r.verdict_display || r.verdict || 'insufficient';
  const body = document.createElement('div');
  const parts = String(r.answer || '').split(/(\[(?:PMID\s*\d+|DEMO:[^\]]+)\])/g);
  parts.forEach(part => {
    const m = part.match(/^\[(?:PMID\s*(\d+)|(DEMO:[^\]]+))\]$/);
    if(!m){ body.appendChild(document.createTextNode(part)); return; }
    if(m[1]){
      const a=document.createElement('a'); a.className='cite'; a.target='_blank'; a.rel='noopener';
      a.href='https://pubmed.ncbi.nlm.nih.gov/'+m[1]+'/'; a.textContent='[PMID '+m[1]+']';
      body.appendChild(a);
    } else {
      const span=document.createElement('span'); span.className='badge'; span.textContent=part;
      body.appendChild(span);
    }
  });
  wrap.appendChild(v); wrap.appendChild(body);
  area.appendChild(wrap);
  const meta = document.createElement('div');
  meta.className = 'meta';
  meta.textContent = `backend ${r.backend || '?'} | reader ${r.reader || '?'} | ${Math.round(r.latency_ms||0)} ms | ${(r.usage||{}).total_tokens||0} tokens | confidence ${(r.confidence||0).toFixed(2)}`;
  area.appendChild(meta);
  (r.steps||[]).forEach(s => {
    const row = document.createElement('div'); row.className='step';
    const dot = document.createElement('div'); dot.className='sd';
    dot.style.background = s.status === 'pass' ? 'var(--green)' : 'var(--amber)';
    const txt = document.createElement('div');
    const b = document.createElement('b'); b.textContent = s.name || '';
    const sp = document.createElement('span'); sp.textContent = `${Math.round(s.ms||0)} ms - ${s.detail || ''}`;
    txt.appendChild(b); txt.appendChild(sp);
    row.appendChild(dot); row.appendChild(txt); area.appendChild(row);
  });
  $('emptyHint').style.display = 'none';
  $('backendTag').textContent = r.backend || '';
}

function svgEl(name, attrs){
  const el = document.createElementNS('http://www.w3.org/2000/svg', name);
  Object.entries(attrs||{}).forEach(([k,v]) => el.setAttribute(k,v));
  return el;
}

function renderGraph(g){
  const pane = $('pane-graph'); pane.innerHTML='';
  const plan = last.plan || {};
  if((plan.entities||[]).length || plan.intent){
    const box=document.createElement('div'); box.className='pathline';
    const ents=(plan.entities||[]).map(e=>`${e.name} (${e.type})`).join(' + ') || 'none';
    box.textContent=`PLAN  intent=${plan.intent || 'other'} | entities=${ents} | relations=${(plan.relations||[]).join(', ') || 'auto'} | planner=${plan.planner || '?'}`;
    pane.appendChild(box);
  }
  const paths = (last.paths||[]);
  paths.slice(0,4).forEach(p => {
    const div = document.createElement('div'); div.className='pathline'; div.textContent = p.text || '';
    pane.appendChild(div);
  });
  let nodes = ((g||{}).nodes||[]).filter(n => n.kind !== 'source').slice(0,26);
  const ids = new Set(nodes.map(n => n.id));
  const edges = ((g||{}).edges||[]).filter(e => e.source && e.target && ids.has(e.source) && ids.has(e.target));
  if(!nodes.length){
    pane.innerHTML += '<div class="empty"><b>No graph path returned.</b><br>This can be the correct refusal state.</div>';
    return;
  }
  const W=860,H=470,cx=W/2,cy=H/2+8,R=Math.min(W,H)*0.32;
  const pos={};
  nodes.forEach((n,i)=>{ const a=-Math.PI/2+2*Math.PI*i/Math.max(1,nodes.length); pos[n.id]=[cx+R*Math.cos(a),cy+R*Math.sin(a)]; });
  if(nodes.length===1) pos[nodes[0].id]=[cx,cy];
  const svg = svgEl('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':'Knowledge graph pathway'});
  const defs = svgEl('defs');
  const marker = svgEl('marker',{id:'arrow',viewBox:'0 0 10 10',refX:'9',refY:'5',markerWidth:'6',markerHeight:'6',orient:'auto-start-reverse'});
  const mpath = svgEl('path',{d:'M 0 0 L 10 5 L 0 10 z',fill:'#94a3b8'}); marker.appendChild(mpath); defs.appendChild(marker); svg.appendChild(defs);
  const colors={Drug:'#2563eb',Enzyme:'#7c3aed',Condition:'#059669',Outcome:'#d97706',Biomarker:'#db2777',Guideline:'#0891b2',Intervention:'#4f46e5',Concept:'#64748b'};
  edges.forEach((e,idx)=>{
    const [x1,y1]=pos[e.source], [x2,y2]=pos[e.target];
    svg.appendChild(svgEl('line',{x1,y1,x2,y2,stroke:'#94a3b8','stroke-width':'2','marker-end':'url(#arrow)'}));
    const mx=(x1+x2)/2, my=(y1+y2)/2+(idx%2?12:-12);
    svg.appendChild(svgEl('rect',{x:mx-42,y:my-9,width:'84',height:'17',rx:'4',fill:'#f8fafc',stroke:'#e2e8f0'}));
    const t=svgEl('text',{x:mx,y:my+3,'text-anchor':'middle','font-family':'ui-monospace,monospace','font-size':'9.5',fill:'#475569'});
    t.textContent=trunc(e.label,20); svg.appendChild(t);
  });
  nodes.forEach(n=>{
    const [x,y]=pos[n.id], color=colors[n.type]||'#64748b';
    svg.appendChild(svgEl('circle',{cx:x,cy:y,r:'27',fill:color,opacity:'0.14',stroke:color,'stroke-width':'2'}));
    const k=svgEl('text',{x,y:y+4,'text-anchor':'middle','font-size':'10','font-weight':'700',fill:color});
    k.textContent=trunc((n.type||'CON').toUpperCase(),3); svg.appendChild(k);
    const l=svgEl('text',{x,y:y+44,'text-anchor':'middle','font-size':'11.5','font-weight':'700',fill:'#0f172a'});
    l.textContent=trunc(n.label || n.id,22); svg.appendChild(l);
    const d=svgEl('text',{x,y:y+57,'text-anchor':'middle','font-size':'9',fill:'#64748b'});
    d.textContent=n.type || 'Concept'; svg.appendChild(d);
  });
  pane.appendChild(svg);
  const miss = ((last.seed_debug||{}).missing||[]);
  if(miss.length){ const c=document.createElement('div'); c.className='muted'; c.style.marginTop='8px'; c.textContent='Unresolved terms: '+miss.join(', '); pane.appendChild(c); }
}

function renderSources(r){
  const pane=$('pane-sources'); pane.innerHTML='';
  const list=r.sources||[];
  if(!list.length){ pane.innerHTML='<div class="toast info">No source passage was retrieved. This is the intended refusal state, not a guess.</div>'; return; }
  list.slice(0,8).forEach(s=>{
    const card=document.createElement('div'); card.className='srccard';
    const badge=document.createElement('span'); badge.className='badge'+(s.demo?' demo':''); badge.textContent=s.demo?'DEMO':(s.cited?'CITED':'SUPPORT');
    const title=document.createElement('b'); title.textContent=s.display_id || s.source_id || '';
    card.appendChild(badge); card.appendChild(title);
    if(s.pmid){
      const link=document.createElement('a'); link.className='cite'; link.target='_blank'; link.rel='noopener';
      link.href='https://pubmed.ncbi.nlm.nih.gov/'+s.pmid+'/'; link.textContent=' PubMed';
      card.appendChild(link);
    }
    const meta=document.createElement('div'); meta.className='snip'; meta.textContent=`${s.title || ''} - score ${s.score ?? ''}`; card.appendChild(meta);
    const q=document.createElement('div'); q.className='quote'; q.textContent=s.quote || ''; card.appendChild(q);
    const snip=document.createElement('div'); snip.className='snip'; snip.textContent=s.snippet || ''; card.appendChild(snip);
    pane.appendChild(card);
  });
}

function renderTemporal(r){
  const pane=$('pane-temporal'); pane.innerHTML='';
  const t=r.temporal||{};
  const head=document.createElement('div'); head.className='meta';
  head.textContent=`Evidence cutoff: ${t.as_of || 'today'} | superseded facts in slice: ${(t.superseded||[]).length}`;
  pane.appendChild(head);
  (t.superseded||[]).forEach(item=>{
    const box=document.createElement('div'); box.className='toast err';
    box.textContent=`RETIRED: ${item.relation}\ninvalidated_at: ${item.invalidated_at || ''}\n${item.quote || ''}`;
    pane.appendChild(box);
  });
  if(!(t.superseded||[]).length){ const box=document.createElement('div'); box.className='toast info'; box.textContent='No retired relation appears in this retrieved slice.'; pane.appendChild(box); }
  if(t.note){ const c=document.createElement('div'); c.className='muted'; c.style.marginTop='8px'; c.textContent=t.note; pane.appendChild(c); }
  const tip=document.createElement('div'); tip.className='srccard'; tip.style.marginTop='12px';
  tip.innerHTML='<b>Try the temporal replay</b><br><span class="muted">Pick a cutoff before 2025-02-01 and ask about anticoagulation. The 2025 guideline is hidden from the graph, while older evidence remains queryable.</span>';
  pane.appendChild(tip);
}

async function ask(){
  const question=$('question').value.trim(); if(!question) return;
  const btn=$('askBtn'); btn.disabled=true;
  $('askState').innerHTML='<span class="spinner"></span> Traversing graph and grounding evidence...';
  try{
    const as_of=$('useCutoff').checked ? $('asOf').value : null;
    const res=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,as_of})});
    const data=await res.json();
    if(!res.ok || data.error) throw new Error(data.error || 'query failed');
    last=data; renderAnswer(data); renderGraph(data.graph); renderSources(data); renderTemporal(data);
    $('askState').textContent=`${Math.round(data.latency_ms||0)} ms`;
  }catch(e){
    $('askState').textContent='';
    const box=document.createElement('div'); box.className='toast err'; box.textContent=String(e);
    $('answerArea').appendChild(box);
  }finally{ btn.disabled=false; }
}

$('askBtn').addEventListener('click', ask);
$('question').addEventListener('keydown', e=>{ if((e.metaKey||e.ctrlKey)&&e.key==='Enter') ask(); });

$('ingBtn').addEventListener('click', async ()=>{
  const payload={source_id:$('ingSource').value.trim(),event_time:$('ingDate').value,title:$('ingTitle').value.trim(),text:$('ingText').value.trim()};
  if(!payload.text){ $('ingStatus').innerHTML='<div class="toast err">Paste text first.</div>'; return; }
  const btn=$('ingBtn'); btn.disabled=true; $('ingStatus').innerHTML='<div class="toast info"><span class="spinner"></span>Extracting and writing graph facts...</div>';
  try{
    const res=await fetch('/api/ingest',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const data=await res.json(); if(!res.ok || data.error) throw new Error(data.error||'ingest failed');
    $('ingStatus').innerHTML=`<div class="toast ok">Ingested ${data.entities} entities and ${data.relations} relations. Ask a question now.</div>`;
    refreshHealth();
  }catch(e){ $('ingStatus').innerHTML=`<div class="toast err">${e}</div>`; }
  finally{ btn.disabled=false; }
});

refreshHealth();
setInterval(refreshHealth, 20000);
</script>
</body>
</html>
"""


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"VeriMed UI: http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

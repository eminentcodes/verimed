const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (n) => Number(n || 0).toLocaleString('en-US');
const clock = () => new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});

function addMsg(role, html, meta) {
  const wrap = document.createElement('div');
  wrap.className = 'msg' + (role === 'user' ? ' user' : '');
  wrap.innerHTML = `<span class="ava">${role === 'user' ? 'YOU' : 'VM'}</span>
    <div class="bubble"><div class="who">${role === 'user' ? 'You' : 'VeriMed'}</div>${html}
    <div class="msg-time">${clock()}${meta ? ' - ' + esc(meta) : ''}</div></div>`;
  $('chatScroll').appendChild(wrap);
  $('chatScroll').scrollTop = $('chatScroll').scrollHeight;
  return wrap;
}

function typing(on) {
  let el = document.getElementById('typingRow');
  if (on && !el) {
    el = document.createElement('div');
    el.id = 'typingRow'; el.className = 'msg';
    el.innerHTML = '<span class="ava">VM</span><div class="bubble"><div class="typing"><i></i><i></i><i></i></div></div>';
    $('chatScroll').appendChild(el);
    $('chatScroll').scrollTop = $('chatScroll').scrollHeight;
  }
  if (!on && el) el.remove();
}

async function loadHealth() {
  try {
    const r = await fetch('/api/health');
    const h = await r.json();
    const el = $('backendStatus');
    if (h.ok) {
      el.className = 'status';
      el.innerHTML = `<i></i><span>${esc((h.backend || 'graph').replace('Store',''))} connected</span>`;
      const papers = h.sources || h.documents || (h.manifest && h.manifest.sources) || 0;
      const links = h.relations || h.edges || (h.manifest && h.manifest.extracted_relations) || 0;
      const ents = h.entities || h.nodes || (h.manifest && h.manifest.extracted_entities) || 0;
      if (papers) $('statPapers').textContent = fmt(papers);
      if (links) $('statLinks').textContent = fmt(links);
      if (ents) $('statEntities').textContent = fmt(ents);
      $('dateline').textContent = 'as of ' + new Date().toLocaleDateString('en-GB', {day:'2-digit', month:'short'});
    } else {
      el.className = 'status off';
      el.innerHTML = '<i></i><span>Graph unavailable</span>';
    }
  } catch (e) {
    const el = $('backendStatus');
    el.className = 'status off';
    el.innerHTML = '<i></i><span>Graph unavailable</span>';
  }
}

async function ask(question) {
  question = (question || '').trim();
  if (!question) return;
  const btn = $('sendBtn');
  btn.disabled = true;
  $('latencyHint').textContent = '';
  addMsg('user', esc(question));
  typing(true);
  $('question').value = '';
  $('question').style.height = 'auto';
  const t0 = performance.now();
  try {
    const res = await fetch('/api/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question, as_of: $('asOf').value || null})
    });
    const data = await res.json();
    const elapsed = Math.round(performance.now() - t0);
    if (!res.ok || data.error) throw new Error(data.error || 'The server could not answer.');
    typing(false);
    renderChat(data, question);
    renderJourney(data, question);
    $('latencyHint').textContent = `${(data.latency_ms || elapsed).toFixed(0)} ms - ${fmt(data.usage?.total_tokens || 0)} tokens`;
  } catch (err) {
    typing(false);
    addMsg('assistant', `<b>Something went wrong.</b><br>${esc(err.message)}<br><span style="color:var(--muted)">Is the local server still running?</span>`);
  } finally {
    btn.disabled = false;
    $('question').focus();
  }
}

function renderChat(data, question) {
  const refused = data.status !== 'VERIFIED';
  const cites = (data.citations || []).slice(0, 6).map(c => {
    const id = String(c).replace('PMID:', '');
    return /^\d+$/.test(id) ? `<a class="mini-cite" href="https://pubmed.ncbi.nlm.nih.gov/${id}/" target="_blank" rel="noreferrer">PMID ${id}</a>` : `<span class="mini-cite">${esc(c)}</span>`;
  }).join('');
  const text = esc(data.answer || 'No answer was returned.');
  const head = refused
    ? `<b>Not enough evidence.</b><br>`
    : `<b>${esc((data.verdict_display || data.verdict || '').toUpperCase())}</b> - `;
  addMsg('assistant', `${head}${text}<div>${cites}</div>`, `${(data.latency_ms || 0).toFixed(0)} ms`);
}

function renderJourney(data, question) {
  $('journeyEmpty').hidden = true;
  $('journeyBody').hidden = false;
  $('askedQuestion').textContent = question;
  const refused = data.status !== 'VERIFIED';
  const verdict = String(data.verdict_display || data.verdict || '').toLowerCase();
  $('journeyTitle').textContent = refused ? 'No answer - and that is the answer.' : 'Here is the path we walked.';
  $('journeySub').textContent = refused
    ? 'The corpus does not contain the concepts this question needs, so VeriMed stops instead of guessing.'
    : 'Each step below is replayable. The citations are the papers the answer rests on.';
  const vLabel = refused ? 'refused' : verdict.replace('insufficient evidence', 'no evidence');
  $('badgeValue').textContent = refused ? '0' : (data.citations || []).length;
  $('badgeLabel').textContent = refused ? 'guesses' : 'sources cited';

  const steps = Array.isArray(data.steps) ? data.steps.slice() : [];
  steps.push({name: 'Answer written', status: refused ? 'warn' : 'pass', detail: refused ? (data.reason || 'Stopped at the coverage gate.') : `reader: ${data.reader || 'evidence-only'}`, ms: data.latency_ms || 0});
  $('timeline').innerHTML = steps.map(s => {
    const cls = s.status === 'pass' ? 'done' : s.status === 'warn' ? 'warn' : 'active';
    return `<div class="tl-step ${cls}"><span class="tl-dot"></span>
      <div class="tl-title">${esc(s.name)}<span>${Number(s.ms || 0).toFixed(0)} ms</span></div>
      <div class="tl-body">${esc(s.detail || '')}</div></div>`;
  }).join('');

  const topClass = refused ? (String(data.status).includes('MISSING') ? 'refused' : 'insufficient') : '';
  const cites = (data.citations || []).map(c => {
    const id = String(c).replace('PMID:', '');
    const demo = !/^\d+$/.test(id);
    return `<a class="cite ${demo ? 'demo' : ''}" ${demo ? '' : `href="https://pubmed.ncbi.nlm.nih.gov/${id}/" target="_blank" rel="noreferrer"`}>${esc(c)}</a>`;
  }).join('');
  const u = data.usage || {};
  $('verdict').innerHTML = `<div class="verdict-card">
    <div class="verdict-top ${topClass}"><b>${refused ? 'Safety gate' : 'Verdict'}</b><span class="v">${esc(refused ? 'Not enough evidence' : (data.verdict_display || data.verdict || '').toUpperCase())}</span></div>
    <div class="verdict-body">${esc(data.answer || '')}
      <div class="cites">${cites || '<span class="cite">no citations</span>'}</div>
      <div class="meta-row"><span><b>Backend</b> ${esc((data.backend || 'graph').replace('Store',''))}</span><span><b>Reader</b> ${esc(data.reader || '-')}</span><span><b>Tokens</b> ${fmt(u.total_tokens || 0)}</span><span><b>Time</b> ${(data.latency_ms || 0).toFixed(0)} ms</span></div>
    </div></div>`;

  renderGraph(data);
  renderSources(data);
  renderTemporal(data);
}

function renderGraph(data) {
  const paths = Array.isArray(data.paths) ? data.paths : [];
  const nodes = (data.graph && data.graph.nodes) || [];
  const edges = (data.graph && data.graph.edges) || [];
  if (!paths.length && !edges.length) {
    $('graphCard').innerHTML = `<div class="card"><div class="card-head"><b>Proof path</b><span class="hint">no graph walk for this question</span></div>
      <div class="card-body"><div class="empty" style="padding:18px">This question is answered from the source abstracts. Graph traversal runs for interaction, causal, and drug questions.</div></div></div>`;
    return;
  }
  const flow = paths.map(p => `<div class="path-row" style="margin:0 0 8px">${String(p.text || '').split('|').map(part => {
    const bits = part.trim().match(/^(.+?)\s*-\[\s*([A-Z_]+)\s*\]->\s*(.+)$/);
    return bits ? `<span class="node">${esc(bits[1])}</span><span class="arrow">-></span><span class="edge">${esc(bits[2].replace(/_/g,' '))}</span><span class="arrow">-></span><span class="node out">${esc(bits[3])}</span>` : `<span class="node">${esc(part.trim())}</span>`;
  }).join('')}</div>`).join('');
  const seeds = nodes.filter(n => n.seed).slice(0, 6);
  const width = 620, height = 190;
  const positioned = seeds.map((n, i) => ({...n, x: 90 + (i % 3) * 220, y: 60 + Math.floor(i / 3) * 80}));
  const svgNodes = positioned.map(n => `<g><circle cx="${n.x}" cy="${n.y}" r="34" fill="#eeedff" stroke="#8f86f2"/><text x="${n.x}" y="${n.y + 4}" text-anchor="middle" font-size="9.5" fill="#0d0379" font-family="Segoe UI, sans-serif">${esc(String(n.label).slice(0, 14))}</text></g>`).join('');
  $('graphCard').innerHTML = `<div class="card"><div class="card-head"><b>Proof path</b><span class="hint">${edges.length} links - ${nodes.length} concepts</span></div>
    <div class="card-body">${flow}
      <div class="graph-box"><svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Graph path">${svgNodes || `<text x="20" y="100" font-size="11" fill="#9a99ac">Graph evidence attached to the sources below.</text>`}</svg></div>
      <div class="legend"><span><i style="background:#eeedff;border:1px solid #8f86f2"></i>clinical concept</span><span><i style="background:#d9f2e5"></i>source-backed claim</span><span><i style="background:#ffe8d2"></i>relation</span></div>
    </div></div>`;
}

function renderSources(data) {
  const sources = Array.isArray(data.sources) ? data.sources : [];
  if (!sources.length) {
    $('sourcesCard').innerHTML = '';
    return;
  }
  $('sourcesCard').innerHTML = `<div class="card"><div class="card-head"><b>Sources behind the answer</b><span class="hint">${sources.length} paper${sources.length === 1 ? '' : 's'}</span></div>
    <div class="card-body">${sources.map(s => {
      const pmid = String(s.pmid || s.source_id || '').replace('PMID:', '');
      const link = /^\d+$/.test(pmid) ? `https://pubmed.ncbi.nlm.nih.gov/${pmid}/` : '';
      const quote = s.quote || s.snippet || '';
      return `<article class="source">
        <div class="source-top"><b>${esc(s.title || s.display_id || s.source_id)}</b>
          ${s.demo ? '<span class="src-badge">demo note</span>' : ''}
          ${link ? `<a href="${link}" target="_blank" rel="noreferrer">PMID ${esc(pmid)} ^</a>` : `<span style="margin-left:auto;font-family:var(--mono);font-size:10.5px;color:var(--faint)">${esc(s.display_id || '')}</span>`}
        </div>
        <p>"${esc(String(quote).slice(0, 420))}"</p>
      </article>`;
    }).join('')}</div></div>`;
}

function renderTemporal(data) {
  const t = data.temporal || {};
  const superseded = Array.isArray(t.superseded) ? t.superseded : [];
  if (!superseded.length) { $('temporalCard').innerHTML = ''; return; }
  $('temporalCard').innerHTML = `<div class="card"><div class="card-head"><b>Temporal audit</b><span class="hint">${t.as_of ? 'as of ' + esc(t.as_of) : 'latest evidence'}</span></div>
    <div class="card-body">${superseded.map(s => `<div class="temporal" style="margin-bottom:10px"><span class="badge">retired</span>
      <span><b>${esc(s.from || s.claim || s.source_id || 'older claim')}</b> was replaced by a newer finding${s.to ? `: ${esc(s.to)}` : ''}.</span></div>`).join('')}</div></div>`;
}

async function ingest() {
  const text = $('ingText').value.trim();
  if (!text) { $('ingestMsg').textContent = 'Paste an abstract first.'; return; }
  const btn = $('ingestBtn');
  btn.disabled = true;
  $('ingestMsg').textContent = 'Reading and linking the note...';
  try {
    const res = await fetch('/api/ingest', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, source_id: $('ingId').value.trim() || 'LIVE:NOTE-001', title: $('ingTitle').value.trim() || 'Live note', event_time: new Date().toISOString().slice(0, 10)})});
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || 'Ingest failed');
    $('ingestMsg').textContent = `Added ${data.entities ?? 'the'} concepts and ${data.relations ?? 'the'} links. Ask about it now.`;
    $('ingText').value = '';
    loadHealth();
  } catch (e) {
    $('ingestMsg').textContent = 'Could not ingest: ' + e.message;
  } finally { btn.disabled = false; }
}

$('askForm').addEventListener('submit', (e) => { e.preventDefault(); ask($('question').value); });
$('question').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask($('question').value); }
});
$('question').addEventListener('input', function () {
  this.style.height = 'auto';
  this.style.height = Math.min(this.scrollHeight, 110) + 'px';
});
document.querySelectorAll('[data-q]').forEach(b => b.addEventListener('click', () => ask(b.dataset.q)));
$('ingestToggle').addEventListener('click', () => $('ingestBox').classList.toggle('open'));
$('ingestBtn').addEventListener('click', ingest);
loadHealth();

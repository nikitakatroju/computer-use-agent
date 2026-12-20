"""Practical local web control console with session token auth, CSRF checks, and safe DOM rendering."""

from __future__ import annotations

import hmac
import json
import secrets
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from agent.orchestrator import ComputerUseAgent
from monitoring.logger import get_logger

logger = get_logger("ui.web_console")

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_BODY_BYTES = 65_536  # 64 KB cap against memory exhaustion

CONSOLE_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Computer-Use AI Agent Console</title>
<style>
  :root {
    --bg: #0f1419; --card: #161d26; --border: #273241; --text: #e6edf3;
    --muted: #8b9bb0; --accent: #3b82f6; --ok: #22c55e; --warn: #f59e0b; --err: #ef4444;
  }
  * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); padding: 16px; }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 16px; border-bottom: 1px solid var(--border); padding-bottom: 12px; }
  h1 { margin: 0; font-size: 1.25rem; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; }
  button { background: var(--card); color: var(--text); border: 1px solid var(--border); padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); border-color: var(--accent); }
  button.danger { background: var(--err); border-color: var(--err); }
  button.ok { background: var(--ok); border-color: var(--ok); color: #08120c; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 14px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }
  .card h2 { margin: 0 0 10px 0; font-size: 0.95rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .row { display: flex; gap: 8px; margin-bottom: 10px; }
  input[type=text] { flex: 1; background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 0.78rem; font-weight: 700; background: #263140; }
  .badge.ok { background: #14532d; color: #86efac; }
  .badge.warn { background: #78350f; color: #fde68a; }
  .badge.err { background: #7f1d1d; color: #fecaca; }
  .metrics { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
  .metric { background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 8px; }
  .metric .label { font-size: 0.75rem; color: var(--muted); }
  .metric .val { font-size: 1.05rem; font-weight: 700; margin-top: 2px; }
  pre, .list { background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 8px; max-height: 210px; overflow-y: auto; font-size: 0.82rem; margin: 0; white-space: pre-wrap; }
  .item { padding: 6px 0; border-bottom: 1px solid var(--border); }
  .item:last-child { border-bottom: none; }
</style>
</head>
<body>
  <header>
    <div>
      <h1>Real-Time Computer-Use AI Agent</h1>
      <div style="margin-top:4px;font-size:0.84rem;color:var(--muted);">
        Status: <span id="statusBadge" class="badge">idle</span>
        &nbsp;Mode: <span id="modeBadge" class="badge">dry-run</span>
        &nbsp;Window: <span id="activeWindow">—</span>
      </div>
    </div>
    <div class="controls">
      <button class="primary" id="btnStart">Start Agent</button>
      <button id="btnStop">Stop Agent</button>
      <button id="micBtn">Enable Mic</button>
      <button class="danger" id="btnInterrupt">Interrupt Task</button>
    </div>
  </header>

  <div class="grid">
    <div class="card">
      <h2>Voice / Instruction Input &amp; Live Transcription</h2>
      <div class="row">
        <input id="cmdInput" type="text" placeholder="Simulate spoken command (e.g., 'Open Chrome', 'Actually, open YouTube instead.')" />
        <button id="btnPartial">Partial</button>
        <button class="primary" id="btnFinal">Send Final</button>
      </div>
      <div style="font-size:0.8rem;color:var(--muted);margin-bottom:6px;">
        Mic: <span id="micInfo">—</span>
      </div>
      <div id="transcripts" class="list">No transcripts yet.</div>
    </div>

    <div class="card">
      <h2>Active Instruction &amp; Planned Actions</h2>
      <div id="curInstruction" style="margin-bottom:8px;font-size:0.88rem;">None</div>
      <div id="clarificationBox" style="color:var(--warn);font-size:0.85rem;margin-bottom:8px;"></div>
      <pre id="plannedActions">[]</pre>
    </div>

    <div class="card">
      <h2>High-Risk Safety Confirmations</h2>
      <div id="confirmations" class="list">No pending confirmations.</div>
    </div>

    <div class="card">
      <h2>Live Performance Metrics</h2>
      <div class="metrics" id="metricsGrid"></div>
    </div>

    <div class="card">
      <h2>Execution History</h2>
      <div id="history" class="list">No executed actions yet.</div>
    </div>

    <div class="card">
      <h2>Errors &amp; Provider Diagnostics</h2>
      <div id="providers" style="font-size:0.8rem;color:var(--muted);margin-bottom:8px;"></div>
      <div id="errors" class="list">No errors recorded.</div>
    </div>
  </div>

<script>
const AGENT_TOKEN = __AGENT_TOKEN_JSON__;
let micEnabled = false;

async function post(url, body={}) {
  const res = await fetch(url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-Agent-Token': AGENT_TOKEN
    },
    body: JSON.stringify(body)
  });
  await refresh();
  return res.json();
}

document.getElementById('btnStart').addEventListener('click', () => post('/api/start'));
document.getElementById('btnStop').addEventListener('click', () => post('/api/stop'));
document.getElementById('micBtn').addEventListener('click', () => post('/api/mic', {enabled: !micEnabled}));
document.getElementById('btnInterrupt').addEventListener('click', () => post('/api/interrupt'));
document.getElementById('btnPartial').addEventListener('click', () => sendTranscript(false));
document.getElementById('btnFinal').addEventListener('click', () => sendTranscript(true));

async function sendTranscript(isFinal) {
  const inp = document.getElementById('cmdInput');
  const text = inp.value.trim();
  if (!text) return;
  await post('/api/transcript', {text, is_final: isFinal});
  if (isFinal) inp.value = '';
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({
    '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'
  }[c]));
}

async function refresh() {
  const res = await fetch('/api/state', {headers: {'X-Agent-Token': AGENT_TOKEN}});
  const s = await res.json();
  micEnabled = !!s.microphone.enabled;

  const sb = document.getElementById('statusBadge');
  sb.textContent = (s.running ? 'running: ' : 'stopped: ') + s.task_status;
  sb.className = 'badge ' + (s.running ? 'ok' : '');
  document.getElementById('modeBadge').textContent = s.dry_run ? 'dry-run (safe)' : 'live execution';
  document.getElementById('activeWindow').textContent = s.environment.active_window || '—';

  const mb = document.getElementById('micBtn');
  mb.textContent = micEnabled ? 'Disable Mic' : 'Enable Mic';
  document.getElementById('micInfo').textContent =
    `enabled=${s.microphone.enabled}, available=${s.microphone.available}, vad=${s.microphone.vad_backend}, asr=${s.microphone.asr_provider}` +
    (s.microphone.error ? ` (${s.microphone.error})` : '');

  document.getElementById('transcripts').innerHTML = s.transcripts.length
    ? s.transcripts.slice().reverse().map(t =>
        `<div class="item"><span class="badge ${t.is_final ? 'ok' : 'warn'}">${t.is_final ? 'FINAL' : 'PARTIAL'}</span> ${esc(t.text)}</div>`
      ).join('')
    : 'No transcripts yet.';

  const ci = s.current_instruction;
  document.getElementById('curInstruction').innerHTML = ci
    ? `<b>v${esc(ci.version)} [${esc(ci.status)}]</b>: ${esc(ci.text)}<br><span style="color:var(--muted)">Intent: ${esc(s.current_intent ? s.current_intent.goal : '—')}</span>`
    : 'No active instruction.';
  document.getElementById('clarificationBox').textContent = s.clarification || '';
  document.getElementById('plannedActions').textContent = JSON.stringify(s.planned_actions, null, 2);

  // Build confirmation buttons with DOM APIs (zero inline onclick string interpolation).
  const confEl = document.getElementById('confirmations');
  confEl.textContent = '';
  if (!s.pending_confirmations.length) {
    confEl.textContent = 'No pending confirmations.';
  } else {
    for (const c of s.pending_confirmations) {
      const wrap = document.createElement('div');
      wrap.className = 'item';
      const title = document.createElement('div');
      title.innerHTML = `<b>${esc(c.action)}</b> <span class="badge err">${esc(c.risk_level)}</span> — ${esc(c.reason)}`;
      const meta = document.createElement('div');
      meta.style.cssText = 'font-size:0.8rem;color:var(--muted);margin:4px 0;';
      meta.textContent = `Target: ${JSON.stringify(c.target)} Params: ${JSON.stringify(c.parameters)}`;
      const btnOk = document.createElement('button');
      btnOk.className = 'ok';
      btnOk.textContent = 'Approve';
      btnOk.addEventListener('click', () => post('/api/confirm', {command_id: c.command_id, decision: 'approve'}));
      const btnNo = document.createElement('button');
      btnNo.className = 'danger';
      btnNo.style.marginLeft = '6px';
      btnNo.textContent = 'Reject';
      btnNo.addEventListener('click', () => post('/api/confirm', {command_id: c.command_id, decision: 'reject'}));
      wrap.append(title, meta, btnOk, btnNo);
      confEl.appendChild(wrap);
    }
  }

  const m = s.metrics;
  const cards = [
    ['Capture FPS', m.capture_fps],
    ['Perception FPS', m.perception_fps],
    ['Avg Frame Age (s)', (m.frame_age_s && m.frame_age_s.mean != null) ? m.frame_age_s.mean.toFixed(4) : '0.0000'],
    ['Event Queue Depth', `${m.event_queue.size} / ${m.event_queue.capacity}`],
    ['Fast Path / AI Calls', `${m.fast_path_calls} / ${m.model_calls}`],
    ['Cache Hits / Cost ($)', `${m.cache_hits} / $${m.estimated_cost_usd}`],
    ['Task Success Rate', `${(m.task_success_rate * 100).toFixed(1)}% (${m.tasks_succeeded}/${m.tasks_attempted})`],
    ['RSS Memory / CPU', `${m.resources.rss_mb ?? m.resources.traced_mem_mb ?? 'n/a'} MB | ${m.resources.cpu_percent}%`],
  ];
  document.getElementById('metricsGrid').innerHTML = cards.map(
    ([k, v]) => `<div class="metric"><div class="label">${esc(k)}</div><div class="val">${esc(v)}</div></div>`
  ).join('');

  document.getElementById('history').innerHTML = s.history.length
    ? s.history.map(h =>
        `<div class="item"><b>${esc(h.execution.action || h.execution.command_id)}</b> → <span class="badge">${esc(h.execution.status)}</span> (${esc(h.verification.reason || h.execution.reason)})</div>`
      ).join('')
    : 'No executed actions yet.';

  const p = s.providers;
  document.getElementById('providers').textContent =
    `capture=${p.capture_backend} | llm=${p.reasoning_provider} (avail=${p.reasoning_available}) | pydantic=${p.pydantic_active} | uia=${p.accessibility_available} | ocr=${p.ocr_available}`;
  document.getElementById('errors').innerHTML = s.errors.length
    ? s.errors.map(e => `<div class="item"><span class="badge err">${esc(e.source)}</span> ${esc(e.message)}</div>`).join('')
    : 'No errors recorded.';
}

refresh();
setInterval(refresh, 1000);
</script>
</body>
</html>
"""


class AgentWebConsole:
    """Thread-safe loopback-restricted HTTP server with per-session token & Origin protection."""

    def __init__(
        self,
        agent: ComputerUseAgent,
        host: str = "127.0.0.1",
        port: int = 8765,
        auth_token: str | None = None,
        allow_remote: bool = False,
    ) -> None:
        if host not in _LOOPBACK_HOSTS and not allow_remote:
            raise ValueError(
                f"Refusing to bind control console to non-loopback host {host!r} without allow_remote=True"
            )
        self.agent = agent
        self.host = host
        self.port = port
        self.auth_token = auth_token or secrets.token_urlsafe(32)
        self.allow_remote = allow_remote
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _rendered_html(self) -> bytes:
        return CONSOLE_HTML_TEMPLATE.replace(
            "__AGENT_TOKEN_JSON__", json.dumps(self.auth_token)
        ).encode("utf-8")

    def _is_origin_allowed(self, origin: str | None, host_header: str | None) -> bool:
        if not origin:
            return True
        parsed = urlsplit(origin)
        if parsed.scheme not in {"http", "https"}:
            return False
        if parsed.hostname not in _LOOPBACK_HOSTS and not self.allow_remote:
            return False
        if host_header and parsed.netloc and parsed.netloc.lower() != host_header.lower():
            return False
        return True

    def handle_request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        require_auth: bool = False,
    ) -> tuple[int, str, bytes]:
        """Pure request router used by both ThreadingHTTPServer and in-process tests."""
        verb = method.upper()
        clean_path = urlsplit(path).path
        payload = body or {}
        norm_headers = {k.lower(): v for k, v in (headers or {}).items()}

        if require_auth and clean_path.startswith("/api/"):
            origin = norm_headers.get("origin")
            if not self._is_origin_allowed(origin, norm_headers.get("host")):
                return (
                    int(HTTPStatus.FORBIDDEN),
                    "application/json; charset=utf-8",
                    json.dumps({"error": "cross_origin_forbidden"}).encode("utf-8"),
                )
            provided = norm_headers.get("x-agent-token", "")
            if not hmac.compare_digest(provided, self.auth_token):
                return (
                    int(HTTPStatus.UNAUTHORIZED),
                    "application/json; charset=utf-8",
                    json.dumps({"error": "unauthorized_missing_or_invalid_token"}).encode("utf-8"),
                )

        if verb == "GET":
            if clean_path in {"/", "/index.html"}:
                return int(HTTPStatus.OK), "text/html; charset=utf-8", self._rendered_html()
            if clean_path == "/api/state":
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    json.dumps(self.agent.get_state_snapshot()).encode("utf-8"),
                )
            return int(HTTPStatus.NOT_FOUND), "application/json; charset=utf-8", json.dumps({"error": "not_found"}).encode("utf-8")

        if verb == "POST":
            if clean_path == "/api/start":
                self.agent.start()
                out: dict[str, Any] = {"running": True}
            elif clean_path == "/api/stop":
                self.agent.stop()
                out = {"running": False}
            elif clean_path == "/api/mic":
                out = self.agent.toggle_microphone(bool(payload.get("enabled", False)))
            elif clean_path == "/api/transcript":
                text = str(payload.get("text", "")).strip()
                if not text:
                    return (
                        int(HTTPStatus.BAD_REQUEST),
                        "application/json; charset=utf-8",
                        json.dumps({"error": "text_required"}).encode("utf-8"),
                    )
                out = self.agent.submit_transcript(
                    text=text, is_final=bool(payload.get("is_final", True))
                )
            elif clean_path == "/api/interrupt":
                out = self.agent.interrupt(reason=str(payload.get("reason", "ui_interrupt")))
            elif clean_path == "/api/confirm":
                cid = str(payload.get("command_id", ""))
                decision = str(payload.get("decision", "")).lower()
                if decision == "approve":
                    out = self.agent.approve_confirmation(cid)
                elif decision == "reject":
                    out = self.agent.reject_confirmation(cid)
                else:
                    return (
                        int(HTTPStatus.BAD_REQUEST),
                        "application/json; charset=utf-8",
                        json.dumps({"error": "decision must be approve or reject"}).encode("utf-8"),
                    )
            else:
                return (
                    int(HTTPStatus.NOT_FOUND),
                    "application/json; charset=utf-8",
                    json.dumps({"error": "not_found"}).encode("utf-8"),
                )
            return int(HTTPStatus.OK), "application/json; charset=utf-8", json.dumps(out).encode("utf-8")

        return int(HTTPStatus.METHOD_NOT_ALLOWED), "application/json; charset=utf-8", json.dumps({"error": "method_not_allowed"}).encode("utf-8")

    def _build_handler(self):
        console = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug(format, *args)

            def _write(self, code: int, content_type: str, data: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                code, ctype, data = console.handle_request(
                    "GET", self.path, headers=dict(self.headers.items()), require_auth=True
                )
                self._write(code, ctype, data)

            def do_POST(self) -> None:  # noqa: N802
                try:
                    length = int(self.headers.get("Content-Length", "0") or 0)
                except ValueError:
                    self._write(int(HTTPStatus.BAD_REQUEST), "application/json; charset=utf-8", b'{"error":"bad_content_length"}')
                    return
                if length < 0 or length > _MAX_BODY_BYTES:
                    self._write(int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE), "application/json; charset=utf-8", b'{"error":"payload_too_large"}')
                    return
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                except Exception:
                    self._write(int(HTTPStatus.BAD_REQUEST), "application/json; charset=utf-8", b'{"error":"invalid_json"}')
                    return
                code, ctype, data = console.handle_request(
                    "POST", self.path, body=body, headers=dict(self.headers.items()), require_auth=True
                )
                self._write(code, ctype, data)

        return Handler

    def start_background(self) -> tuple[str, int]:
        """Start HTTP server in a daemon thread and return actual (host, port)."""
        self._server = ThreadingHTTPServer((self.host, self.port), self._build_handler())
        actual_host, actual_port = self._server.server_address[:2]
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="agent-web-console",
            daemon=True,
        )
        self._thread.start()
        logger.info("Agent web console listening on http://%s:%d", actual_host, actual_port)
        return str(actual_host), int(actual_port)

    def serve_forever(self) -> None:
        self._server = ThreadingHTTPServer((self.host, self.port), self._build_handler())
        actual_host, actual_port = self._server.server_address[:2]
        print(f"Computer-Use AI Agent Console running at http://{actual_host}:{actual_port}")
        print("Session auth token is automatically embedded in the local page. Press Ctrl+C to stop.")
        try:
            self._server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

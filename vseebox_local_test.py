#!/usr/bin/env python3
"""Test the Watch on vSeeBox bot locally, with no Chatwoot or production changes.

It runs the exact same _run_model() the live bot uses: your OpenCode Go key,
the real watchonvseebox.com tools, and the same system prompt. It does not
touch Chatwoot conversations or the live bot service.

Usage (from /Users/zeb/code/ai-chat-generator):
  .venv/bin/python vseebox_local_test.py            # terminal chat
  .venv/bin/python vseebox_local_test.py --web      # browser UI at 127.0.0.1:5055

The key is read from VSEEBOX_LLM_API_KEY in the environment, or from .env.
"""

import argparse
import logging
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_local_env():
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value and key not in os.environ:
            os.environ[key] = value


load_local_env()

import vseebox_chat as vc  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("werkzeug").setLevel(logging.WARNING)

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>vSeeBox Assistant — local test</title>
<style>
  :root { color-scheme: dark; --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#06b6d4; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
  main { max-width:760px; margin:0 auto; padding:28px 18px 40px; }
  h1 { margin:0 0 4px; font-size:20px; }
  p.sub { margin:0 0 18px; color:var(--muted); font-size:13px; }
  .chips { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }
  .chips button { background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:999px; padding:6px 11px; font-size:13px; cursor:pointer; }
  .chips button:hover { border-color:var(--accent); color:var(--accent); }
  #log { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px; min-height:300px; max-height:60vh; overflow:auto; display:flex; flex-direction:column; gap:12px; }
  .msg { max-width:85%; padding:9px 12px; border-radius:12px; white-space:pre-wrap; word-break:break-word; }
  .msg.user { align-self:flex-end; background:#0e7490; color:#fff; }
  .msg.bot { align-self:flex-start; background:#21262d; border:1px solid var(--border); white-space:normal; }
  .msg.bot a { color:var(--accent); text-decoration:underline; }
  .msg.bot ul, .msg.bot ol { margin:4px 0 4px 20px; padding:0; }
  .msg.bot code { background:#30363d; padding:1px 4px; border-radius:4px; }
  .msg.note { align-self:flex-start; color:var(--muted); font-size:12px; padding:0; background:none; border:none; }
  form { display:flex; gap:8px; margin-top:12px; }
  input[type=text] { flex:1; background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:10px; padding:11px 12px; font-size:15px; }
  input[type=text]:focus { outline:2px solid var(--accent); outline-offset:1px; }
  button.send { background:var(--accent); color:#04212a; font-weight:700; border:0; border-radius:10px; padding:0 18px; cursor:pointer; }
  button.send:disabled { opacity:.5; cursor:default; }
</style>
</head>
<body>
<main>
  <h1>vSeeBox Assistant <span style="color:var(--accent)">— local test</span></h1>
  <p class="sub">Same bot logic as production, using OpenCode Go. Nothing here is sent to Chatwoot or real visitors.</p>
  <div class="chips">
    <button type="button">Is Inception on vSeeBox?</button>
    <button type="button">What channel is CNN right now?</button>
    <button type="button">How much is the vSeeBox and is there a coupon?</button>
    <button type="button">What are a few good new movies?</button>
    <button type="button">How do I connect Trakt?</button>
    <button type="button">How do I install the TV app?</button>
    <button type="button">I need to talk to a human about my account.</button>
  </div>
  <div id="log"><div class="msg note">Try one of the suggestions or ask anything about vSeeBox. Tool calls appear in the terminal running this script.</div></div>
  <form id="form">
    <input id="input" type="text" autocomplete="off" placeholder="Ask about movies, shows, live TV, or the vSeeBox..." autofocus>
    <button class="send" id="send" type="submit">Send</button>
  </form>
</main>
<script>
const log = document.getElementById('log');
const form = document.getElementById('form');
const input = document.getElementById('input');
const send = document.getElementById('send');
let history = [];
let busy = false;

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function inlineMarkdown(s) {
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    (m, label, url) => '<a href="' + url + '" target="_blank" rel="noopener noreferrer">' + label + '</a>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
  return s;
}

function renderMarkdown(text) {
  const lines = String(text || '').replace(/\r\n?/g, '\n').split('\n');
  let html = '';
  let list = null;
  function closeList() { if (list) { html += '</' + list + '>'; list = null; } }
  for (const raw of lines) {
    const line = raw.trimEnd();
    const ul = line.match(/^\s*[-*]\s+(.*)$/);
    const ol = line.match(/^\s*\d+\.\s+(.*)$/);
    if (ul || ol) {
      const type = ul ? 'ul' : 'ol';
      if (list !== type) { closeList(); list = type; html += '<' + type + '>'; }
      html += '<li>' + inlineMarkdown(escapeHtml((ul || ol)[1])) + '</li>';
      continue;
    }
    if (!line.trim()) { closeList(); html += '<br>'; continue; }
    closeList();
    html += inlineMarkdown(escapeHtml(line)) + '<br>';
  }
  closeList();
  return html || escapeHtml(text || '');
}

function add(role, text) {
  const el = document.createElement('div');
  el.className = 'msg ' + role;
  if (role === 'bot') el.innerHTML = renderMarkdown(text);
  else el.textContent = text;
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
  return el;
}

async function ask(question) {
  if (busy || !question.trim()) return;
  busy = true;
  send.disabled = true;
  input.disabled = true;
  add('user', question.trim());
  history.push({ role: 'user', content: question.trim() });
  if (history.length > 30) history = history.slice(-30);
  const pending = add('note', 'Checking watchonvseebox.com...');
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: history }),
    });
    const data = await res.json();
    pending.remove();
    if (!res.ok) {
      add('note', 'Error: ' + (data.error || res.status));
    } else {
      add('bot', data.reply);
      history.push({ role: 'assistant', content: data.reply });
      if (data.handoff) add('note', 'Would hand off to a human' + (data.reason ? ': ' + data.reason : ''));
    }
  } catch (err) {
    pending.remove();
    add('note', 'Error: ' + err);
  }
  busy = false;
  send.disabled = false;
  input.disabled = false;
  input.focus();
}

form.addEventListener('submit', (e) => {
  e.preventDefault();
  const q = input.value;
  input.value = '';
  ask(q);
});
document.querySelectorAll('.chips button').forEach((b) => {
  b.addEventListener('click', () => ask(b.textContent));
});
</script>
</body>
</html>
"""


def clean_history(raw):
    history = []
    for message in (raw or [])[-30:]:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            history.append({"role": role, "content": content.strip()[:4000]})
    return history


def run_cli():
    history = []
    print("vSeeBox Assistant — local test (OpenCode Go). Type 'quit' to exit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in ("quit", "exit"):
            break
        history.append({"role": "user", "content": question})
        history = history[-30:]
        try:
            reply, handoff, reason = vc._run_model(history, 0, "local-cli")
        except Exception as exc:  # noqa: BLE001
            logging.exception("local test failed")
            print(f"\nError: {exc}\n")
            continue
        print(f"\nAssistant: {reply}")
        if handoff:
            print(f"[would hand off to a human: {reason}]")
        print()
        history.append({"role": "assistant", "content": reply})


def run_web(port):
    from flask import Flask, Response, jsonify, request

    if not vc._llm_api_key():
        raise SystemExit(
            "No OpenCode Go key found. Set VSEEBOX_LLM_API_KEY or add it to .env."
        )

    app = Flask(__name__)

    @app.get("/")
    def index():
        return Response(PAGE, mimetype="text/html; charset=utf-8")

    @app.post("/api/chat")
    def chat():
        data = request.get_json(silent=True) or {}
        history = clean_history(data.get("messages"))
        if not history or history[-1]["role"] != "user":
            return jsonify({"error": "No message to answer."}), 400
        try:
            reply, handoff, reason = vc._run_model(history, 0, "local-web")
        except Exception as exc:  # noqa: BLE001
            logging.exception("local web chat failed")
            return jsonify({"error": str(exc)}), 500
        return jsonify({"reply": reply, "handoff": handoff, "reason": reason})

    print(f"Open http://127.0.0.1:{port}/ in your browser. Ctrl-C to stop.")
    app.run(host="127.0.0.1", port=port, threaded=True, debug=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web", action="store_true", help="run a local browser UI")
    parser.add_argument("--port", type=int, default=5055, help="port for --web (default 5055)")
    args = parser.parse_args()
    if not vc._llm_api_key():
        raise SystemExit(
            "No OpenCode Go key found. Set VSEEBOX_LLM_API_KEY or add it to .env."
        )
    if args.web:
        run_web(args.port)
    else:
        run_cli()


if __name__ == "__main__":
    main()

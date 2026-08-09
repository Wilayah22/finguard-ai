import json
import numpy as np
from flask import Flask, request, jsonify, render_template_string
from sentence_transformers import SentenceTransformer
from groq import Groq

app = Flask(__name__)

print("Loading data...")
with open("chunks.json", "r", encoding="utf-8") as f:
    CHUNKS = json.load(f)
EMBEDDINGS = np.load("embeddings.npy")

print("Loading embedding model...")
EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")

client = Groq(timeout=60.0)  # reads GROQ_API_KEY from environment automatically

SYSTEM_PROMPT = """You are FinGuard AI, a compliance assistant grounded strictly in the official regulatory excerpts provided below.

Rules:
1. Answer ONLY using the provided excerpts. Never use outside knowledge.
2. End your answer with a line starting exactly with "CLASSIFICATION:" followed by one of: Covered, Partially Covered, Missing.
   - Covered: the excerpts directly and clearly answer the question.
   - Partially Covered: the excerpts touch the topic but do not fully address it.
   - Missing: the excerpts do not address the question at all.
3. Add a line starting exactly with "SOURCES:" listing the document filenames actually used.
4. Keep the answer concise (3-6 sentences), in your own words.
5. This is a prototype for demo purposes, not licensed legal or financial advice.
"""

def cosine_similarity(query_vec, all_vecs):
    query_norm = query_vec / np.linalg.norm(query_vec)
    all_norm = all_vecs / np.linalg.norm(all_vecs, axis=1, keepdims=True)
    return all_norm @ query_norm

def search(query, top_k=5):
    query_vec = EMBED_MODEL.encode([query], convert_to_numpy=True)[0]
    scores = cosine_similarity(query_vec, EMBEDDINGS)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [{
        "score": float(scores[idx]),
        "source": CHUNKS[idx]["source"],
        "text": CHUNKS[idx]["text"]
    } for idx in top_indices]

def ask_llm(question, context_chunks):
    context_text = "\n\n".join(f"[Source: {c['source']}]\n{c['text']}" for c in context_chunks)
    user_message = f"Question: {question}\n\nRelevant excerpts:\n{context_text}"
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=600,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ]
    )
    return response.choices[0].message.content

@app.route("/")
def home():
    return render_template_string(HTML_PAGE)

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "empty question"}), 400
    chunks = search(question, top_k=5)
    answer = ask_llm(question, chunks)
    return jsonify({"answer": answer})

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>FinGuard AI</title>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#0A0D0A; --panel:#0E130F; --border: rgba(57,255,142,0.28); --border-strong: rgba(57,255,142,0.55);
    --green:#3CFF8E; --green-dim:#2A9A5E; --green-bg: rgba(60,255,142,0.08);
    --text:#C9F5D6; --muted:#5E7A66;
  }
  *{box-sizing:border-box;}
  body{margin:0;background:var(--bg);color:var(--text);font-family:'JetBrains Mono',monospace;}
  .wrap{max-width:820px;margin:0 auto;padding:26px 18px 60px;}
  .term{background:var(--panel);border:1px solid var(--border);border-radius:10px;margin-bottom:18px;overflow:hidden;}
  .titlebar{display:flex;align-items:center;gap:10px;padding:10px 14px;background:#0C110D;border-bottom:1px solid var(--border);}
  .dot{width:11px;height:11px;border-radius:50%;} .dot.r{background:#FF5F56;} .dot.y{background:#FFBD2E;} .dot.g{background:#27C93F;}
  .titlebar .path{margin-inline-start:8px;color:var(--muted);font-size:12px;}
  .banner{padding:22px 24px;}
  .banner h1{margin:0 0 8px;color:var(--green);font-size:20px;text-shadow:0 0 14px rgba(60,255,142,.35);}
  .banner p{color:var(--text);opacity:.8;font-size:13px;line-height:1.7;margin:0;}
  .chat-log{max-height:420px;overflow-y:auto;padding:22px 24px 0;}
  .msg{font-size:13px;line-height:1.8;margin-bottom:16px;}
  .msg .who{font-size:11px;margin-bottom:3px;}
  .msg.user .who{color:var(--green-dim);}
  .msg.bot .who{color:var(--green);}
  .msg .body{color:var(--text);opacity:.92;padding-inline-start:14px;border-inline-start:2px solid var(--border);white-space:pre-wrap;}
  .tag{display:inline-block;margin-top:8px;padding:3px 9px;border-radius:4px;font-size:11px;font-weight:700;}
  .tag.covered{background:rgba(60,255,142,.12);color:var(--green);border:1px solid rgba(60,255,142,.3);}
  .tag.partial{background:rgba(255,179,0,.12);color:#FFB300;border:1px solid rgba(255,179,0,.3);}
  .tag.missing{background:rgba(255,92,87,.12);color:#FF5C57;border:1px solid rgba(255,92,87,.3);}
  .src{display:block;margin-top:6px;font-size:10.5px;color:var(--muted);}
  .chat-form{display:flex;gap:8px;padding:16px 24px 22px;}
  .chat-form input{flex:1;padding:10px 12px;border-radius:6px;border:1px solid var(--border);background:#0A0F0B;color:var(--green);font-family:inherit;font-size:13px;}
  .chat-form button{background:transparent;color:var(--green);border:1px solid var(--border-strong);padding:0 18px;border-radius:6px;cursor:pointer;font-family:inherit;font-weight:600;}
  .chips{display:flex;gap:8px;flex-wrap:wrap;padding:0 24px 16px;}
  .chip{font-size:11.5px;background:transparent;border:1px solid var(--border);padding:5px 11px;border-radius:100px;cursor:pointer;color:var(--text);opacity:.85;}
  .footer{padding:14px 24px;font-size:10.5px;color:var(--muted);border-top:1px dashed var(--border);}
</style>
</head>
<body>
<div class="wrap">
  <div class="term">
    <div class="titlebar"><span class="dot r"></span><span class="dot y"></span><span class="dot g"></span>
      <span class="path">finguard@localhost:5000</span></div>
    <div class="banner">
      <h1>FinGuard AI</h1>
      <p>Grounded compliance assistant for Saudi financial regulation. Answers only from the attached knowledge base.</p>
    </div>
    <div class="chips">
      <button class="chip" onclick="ask('What is the difference between Murabaha and Ijara Muntahia Bittamleek?')">Murabaha vs Ijara?</button>
      <button class="chip" onclick="ask('Can an AI model make lending decisions on its own without human review?')">Can AI decide loans alone?</button>
      <button class="chip" onclick="ask('Can personal data be transferred outside Saudi Arabia?')">Data transfer abroad?</button>
    </div>
    <div class="chat-log" id="log"></div>
    <form class="chat-form" onsubmit="event.preventDefault(); ask(document.getElementById('q').value);">
      <input id="q" placeholder="Type your question..." autocomplete="off">
      <button type="submit">Send</button>
    </form>
    <div class="footer">Prototype for the ITU AI Readiness Hackathon. Not licensed financial or legal advice.</div>
  </div>
</div>
<script>
function addMsg(role, html){
  const log = document.getElementById('log');
  const div = document.createElement('div');
  div.className = 'msg ' + (role === 'user' ? 'user' : 'bot');
  div.innerHTML = `<div class="who">${role === 'user' ? 'you>' : 'advisor>'}</div><div class="body">${html}</div>`;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div.querySelector('.body');
}

function formatAnswer(text){
  let classification = '';
  let sources = '';
  let body = text;
  const classMatch = text.match(/CLASSIFICATION:\\s*(.+)/i);
  const srcMatch = text.match(/SOURCES:\\s*(.+)/i);
  if (classMatch) { classification = classMatch[1].trim(); body = body.replace(classMatch[0], ''); }
  if (srcMatch) { sources = srcMatch[1].trim(); body = body.replace(srcMatch[0], ''); }
  let tagClass = 'partial';
  if (/covered/i.test(classification) && !/partial/i.test(classification)) tagClass = 'covered';
  if (/missing/i.test(classification)) tagClass = 'missing';
  let html = body.trim();
  if (classification) html += `<span class="tag ${tagClass}">${classification}</span>`;
  if (sources) html += `<span class="src">Sources: ${sources}</span>`;
  return html;
}

async function ask(question){
  if(!question || !question.trim()) return;
  document.getElementById('q').value = '';
  addMsg('user', question);
  const bodyEl = addMsg('bot', '...');
  try{
    const res = await fetch('/ask', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({question})
    });
    const data = await res.json();
    bodyEl.innerHTML = formatAnswer(data.answer || 'Error generating answer.');
  }catch(e){
    bodyEl.innerHTML = 'Connection error.';
  }
}
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(debug=True, port=5000)

"""
Sentiment Score Studio - Flask app for Render
---------------------------------------------
Model : Keras Sequential ANN (10 -> 8 -> 15 -> 20 -> 1), saved as the 'dl_examp' pickle
Files : app.py, requirements.txt, and the model file (model.keras OR dl_examp OR model.pkl)

No TensorFlow needed: the weights are read from the model archive with h5py and the
forward pass runs in NumPy, so the deploy is small, fast and fits Render's free tier.
"""
import io
import json
import os
import re
import zipfile

import numpy as np
from flask import Flask, jsonify, request

try:
    import h5py
except Exception:  # app still starts (demo mode) if h5py is missing
    h5py = None

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_CANDIDATES = [
    os.environ.get("MODEL_PATH", ""),
    "model.keras", "dl_examp", "model.pkl", "dl_examp.pkl",
]


# ---------------------------------------------------------------------------
# Model loading (NumPy inference, no TensorFlow)
# ---------------------------------------------------------------------------
def _natural_key(path):
    m = re.search(r"([^/]+?)(?:_(\d+))?/vars/0$", path)
    return (m.group(1), int(m.group(2) or 0)) if m else (path, 0)


def _find_archive():
    """Find the model file and return the embedded .keras zip bytes (no unpickling)."""
    searched = []
    for d in (BASE_DIR, os.getcwd()):
        extra = sorted(
            n for n in (os.listdir(d) if os.path.isdir(d) else [])
            if n.startswith("dl_examp") or n.endswith((".pkl", ".pickle", ".keras"))
        )
        for name in MODEL_CANDIDATES + extra:
            if not name:
                continue
            p = name if os.path.isabs(name) else os.path.join(d, name)
            searched.append(p)
            if os.path.isfile(p):
                data = open(p, "rb").read()
                i = data.find(b"PK\x03\x04")
                if i >= 0:
                    return data[i:], p
    raise FileNotFoundError("Model file not found. Looked in: " + ", ".join(searched))


def load_model():
    if h5py is None:
        raise RuntimeError("h5py is not installed.")
    archive, path = _find_archive()
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        weights = z.read("model.weights.h5")
        config = json.loads(z.read("config.json"))

    kernels, biases = {}, {}
    with h5py.File(io.BytesIO(weights), "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and name.startswith("layers/"):
                arr = np.array(obj, dtype=np.float64)
                if name.endswith("vars/0") and arr.ndim == 2:
                    kernels[name] = arr
                elif name.endswith("vars/1") and arr.ndim == 1:
                    biases[name[:-1] + "0"] = arr
        f.visititems(visit)

    layers = [(kernels[k], biases[k]) for k in sorted(kernels, key=_natural_key)]
    acts = [l["config"].get("activation", "linear")
            for l in config["config"]["layers"] if l["class_name"] == "Dense"]
    dim = config["config"]["build_input_shape"][-1]
    for k, b in layers:
        if k.shape[0] != dim or b.shape[0] != k.shape[1]:
            raise RuntimeError("Unexpected weight layout in model file.")
        dim = k.shape[1]
    if len(acts) != len(layers):
        raise RuntimeError("Layer count mismatch between config and weights.")
    return layers, acts, os.path.basename(path)


try:
    LAYERS, ACTS, _name = load_model()
    MODEL_OK = True
    MODEL_STATUS = f"Neural network loaded from '{_name}'"
except Exception as exc:
    LAYERS, ACTS, MODEL_OK = None, None, False
    MODEL_STATUS = f"Demo mode: model could not be loaded ({exc})"
    print(MODEL_STATUS, flush=True)

_ACT = {
    "relu": lambda x: np.maximum(x, 0),
    "linear": lambda x: x,
    "sigmoid": lambda x: 1 / (1 + np.exp(-x)),
    "tanh": np.tanh,
}


def model_predict(features: np.ndarray) -> float:
    x = features.astype(np.float64)
    for (k, b), act in zip(LAYERS, ACTS):
        x = _ACT[act](x @ k + b)
    return float(np.squeeze(x))


# ---------------------------------------------------------------------------
# Feature extraction (unchanged from your original code)
# ---------------------------------------------------------------------------
POS_LEXICON = {
    "good", "great", "awesome", "amazing", "love", "loved", "excellent",
    "fantastic", "best", "nice", "happy", "helpful", "smooth", "perfect",
}
NEG_LEXICON = {
    "bad", "worst", "terrible", "awful", "hate", "hated", "poor",
    "slow", "buggy", "broken", "waste", "disappointed", "horrible", "fail",
}


def _tokens(words):
    return [w.lower().strip(".,!?\"'()[]{}") for w in words]


def extract_features(review_text: str) -> np.ndarray:
    """Map review text into a (1, 10) float32 array matching input shape (None, 10)."""
    text = review_text.strip()
    words = text.split()
    word_count = len(words)
    char_count = len(text)
    avg_len = (char_count / word_count) if word_count else 0.0

    tokens = _tokens(words)
    pos_hits = sum(1 for t in tokens if t in POS_LEXICON)
    neg_hits = sum(1 for t in tokens if t in NEG_LEXICON)

    vector = [
        min(word_count / 50.0, 1.0),
        min(char_count / 300.0, 1.0),
        min(avg_len / 12.0, 1.0),
        min(pos_hits / 5.0, 1.0),
        min(neg_hits / 5.0, 1.0),
        float(pos_hits - neg_hits) / max(word_count, 1),
        sum(1 for c in text if c == "!") / 5.0,
        sum(1 for c in text if c == "?") / 5.0,
        sum(1 for c in text if c.isupper()) / max(char_count, 1),
        float(sum(ord(c) for c in text) % 97) / 97.0,
    ]
    return np.array([vector], dtype=np.float32)


def run_prediction(review_text: str):
    features = extract_features(review_text)
    if MODEL_OK:
        raw_val = model_predict(features)
    else:
        raw_val = float((features[0][3] - features[0][4]) * 2.0 + features[0][5])

    score = float(1.0 / (1.0 + np.exp(-raw_val)))
    score = round(max(0.0, min(1.0, score)), 4)

    if score >= 0.60:
        label, tag = "Positive", "pos"
    elif score <= 0.40:
        label, tag = "Negative", "neg"
    else:
        label, tag = "Neutral", "neu"

    toks = _tokens(review_text.split())
    stats = {
        "words": len(toks),
        "positive_words": sum(1 for t in toks if t in POS_LEXICON),
        "negative_words": sum(1 for t in toks if t in NEG_LEXICON),
    }
    return label, score, round(raw_val, 4), tag, stats


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return (PAGE.replace("__STATUS__", MODEL_STATUS)
                .replace("__OK__", "ok" if MODEL_OK else "demo"))


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json(silent=True) or {}
    text = str(data.get("review", "")).strip()
    if not text:
        return jsonify(error="Please enter a review first."), 400
    if len(text) > 2000:
        return jsonify(error="Review is too long (max 2000 characters)."), 400
    label, score, raw, tag, stats = run_prediction(text)
    return jsonify(sentiment=label, score=score, raw_output=raw, tag=tag, stats=stats)


@app.route("/health")
def health():
    return jsonify(status="ok", model_loaded=MODEL_OK)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sentiment Score Studio</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Outfit:wght@600;700;800&display=swap" rel="stylesheet">
<style>
:root{--bg1:#1b0a33;--bg2:#3a1458;--card:rgba(255,255,255,.07);--line:rgba(255,255,255,.14);
  --text:#fff4f0;--muted:#c9aedb;--v:#ff7a59;--t:#ffc857;--pos:#34d399;--neu:#fcd34d;--neg:#fb7185}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--text);min-height:100vh;
  background:linear-gradient(135deg,var(--bg1),var(--bg2),#5b1a4a);background-size:300% 300%;
  animation:bg 20s ease infinite;overflow-x:hidden}
@keyframes bg{0%,100%{background-position:0 50%}50%{background-position:100% 50%}}
.blob{position:fixed;border-radius:50%;filter:blur(90px);opacity:.33;pointer-events:none;z-index:0}
.b1{width:440px;height:440px;background:var(--v);top:-140px;left:-120px;animation:fl 15s ease-in-out infinite}
.b2{width:380px;height:380px;background:var(--t);bottom:-140px;right:-100px;animation:fl 18s ease-in-out infinite reverse}
.b3{width:260px;height:260px;background:#c026d3;top:50%;left:60%;animation:fl 22s ease-in-out infinite}
@keyframes fl{0%,100%{transform:translate(0,0) scale(1)}33%{transform:translate(40px,-30px) scale(1.1)}66%{transform:translate(-30px,40px) scale(.95)}}
.wrap{position:relative;z-index:1;max-width:860px;margin:0 auto;padding:44px 18px 56px}
@keyframes up{from{opacity:0;transform:translateY(26px)}to{opacity:1;transform:none}}
header{text-align:center;margin-bottom:30px;animation:up .8s both}
.badge{display:inline-flex;gap:8px;align-items:center;padding:6px 14px;border:1px solid var(--line);border-radius:999px;
  background:var(--card);backdrop-filter:blur(10px);color:var(--muted);font-size:.74rem;letter-spacing:.06em;text-transform:uppercase}
.dot{width:8px;height:8px;border-radius:50%;background:var(--t);animation:pulse 2s infinite}
.demo .dot{background:var(--neu)}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(255,200,87,.65)}70%,100%{box-shadow:0 0 0 10px rgba(255,200,87,0)}}
h1{font-family:'Outfit',sans-serif;font-size:clamp(2.1rem,6vw,3.3rem);font-weight:800;margin:18px 0 10px;letter-spacing:-.02em;
  background:linear-gradient(90deg,#fff,#ffd9cc 45%,var(--t));-webkit-background-clip:text;background-clip:text;color:transparent}
header p{color:var(--muted);max-width:520px;margin:0 auto;line-height:1.6}
.card{background:var(--card);border:1px solid var(--line);border-radius:24px;padding:28px;backdrop-filter:blur(18px);
  -webkit-backdrop-filter:blur(18px);box-shadow:0 24px 60px rgba(0,0,0,.38);animation:up .8s both .12s}
label{font-family:'Outfit',sans-serif;font-weight:700;font-size:1rem;display:flex;justify-content:space-between;margin-bottom:10px}
#count{font-family:'Inter';font-weight:500;font-size:.78rem;color:var(--muted)}
textarea{width:100%;min-height:130px;resize:vertical;padding:16px;border-radius:16px;border:1px solid var(--line);
  background:rgba(24,6,40,.55);color:var(--text);font:inherit;font-size:1rem;line-height:1.5;outline:none;transition:.25s}
textarea:focus{border-color:var(--v);box-shadow:0 0 0 4px rgba(255,122,89,.28)}
textarea.bad{border-color:var(--neg);animation:shake .35s}
@keyframes shake{25%{transform:translateX(-5px)}75%{transform:translateX(5px)}}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 4px}
.chip{border:1px solid var(--line);background:transparent;color:var(--muted);padding:7px 13px;border-radius:999px;font:inherit;
  font-size:.8rem;cursor:pointer;transition:.2s}
.chip:hover{color:var(--text);background:rgba(255,255,255,.09);transform:translateY(-2px)}
.row{display:flex;gap:12px;margin-top:18px;flex-wrap:wrap}
button{font:inherit;cursor:pointer;border:none;border-radius:14px;padding:14px 24px;font-weight:700;position:relative;overflow:hidden;transition:.25s}
.go{flex:1;min-width:180px;color:#fff;background:linear-gradient(90deg,var(--v),#ec4899 55%,var(--t));background-size:200% 100%;
  box-shadow:0 12px 30px rgba(255,122,89,.45);font-family:'Outfit',sans-serif;font-size:1.02rem}
.go:hover{transform:translateY(-2px);background-position:100% 0}
.go:active{transform:scale(.98)}
.go[disabled]{opacity:.75;cursor:progress}
.ghost{background:transparent;color:var(--text);border:1px solid var(--line)}
.ghost:hover{background:rgba(255,255,255,.08);transform:translateY(-2px)}
.rip{position:absolute;border-radius:50%;background:rgba(255,255,255,.45);transform:scale(0);animation:rp .6s linear;pointer-events:none}
@keyframes rp{to{transform:scale(4);opacity:0}}
.spin{display:none;width:16px;height:16px;border:2px solid rgba(255,255,255,.4);border-top-color:#fff;border-radius:50%;
  animation:sp .7s linear infinite;margin-right:8px;vertical-align:-3px}
.loading .spin{display:inline-block}
@keyframes sp{to{transform:rotate(360deg)}}
.err{color:var(--neg);font-size:.86rem;min-height:20px;margin-top:10px}
#out{display:none;margin-top:26px;padding:24px;border-radius:20px;background:rgba(24,6,40,.45);border:1px solid var(--line);
  animation:up .6s both;position:relative;overflow:hidden}
.top{display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;font-family:'Outfit',sans-serif;font-weight:700;margin-bottom:6px}
.top small{font-family:'Inter';font-weight:500;color:var(--muted);font-size:.78rem}
.gauge{position:relative;width:min(100%,340px);margin:0 auto}
.gauge svg{width:100%;display:block}
.gauge .track{fill:none;stroke:rgba(255,255,255,.1);stroke-width:16;stroke-linecap:round}
.gauge .fill{fill:none;stroke:url(#gg);stroke-width:16;stroke-linecap:round;stroke-dasharray:251.3;stroke-dashoffset:251.3;
  transition:stroke-dashoffset 1.3s cubic-bezier(.2,.8,.2,1)}
.needle{transform-origin:100px 100px;transform:rotate(-90deg);transition:transform 1.3s cubic-bezier(.2,.8,.2,1)}
.gval{position:absolute;left:0;right:0;bottom:-2px;text-align:center}
.gval b{font-family:'Outfit';font-size:2.5rem;font-weight:800;font-variant-numeric:tabular-nums;display:block;line-height:1}
.gval span{font-size:.72rem;color:var(--muted);text-transform:uppercase;letter-spacing:.07em}
.verdict{text-align:center;margin:20px 0 6px}
.tag{display:inline-flex;align-items:center;gap:8px;padding:9px 20px;border-radius:999px;font-family:'Outfit';font-weight:800;font-size:1.15rem;
  animation:pop .6s both}
.tag.pos{background:rgba(52,211,153,.15);color:var(--pos);border:1px solid rgba(52,211,153,.4)}
.tag.neu{background:rgba(251,191,36,.14);color:var(--neu);border:1px solid rgba(251,191,36,.4)}
.tag.neg{background:rgba(251,113,133,.14);color:var(--neg);border:1px solid rgba(251,113,133,.4)}
@keyframes pop{0%{transform:scale(.6);opacity:0}60%{transform:scale(1.12)}100%{transform:scale(1);opacity:1}}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px;margin-top:18px}
.stat{padding:14px;border-radius:14px;background:var(--card);border:1px solid var(--line);transition:.25s;animation:up .6s both}
.stat:hover{transform:translateY(-3px)}
.stat small{display:block;color:var(--muted);font-size:.7rem;text-transform:uppercase;letter-spacing:.06em;margin-bottom:6px}
.stat b{font-family:'Outfit';font-size:1.35rem}
.quote{margin-top:16px;padding:13px 16px;border-left:4px solid var(--v);border-radius:10px;background:var(--card);color:#f3deef;font-size:.93rem;line-height:1.5;word-break:break-word}
.hist{list-style:none;margin-top:20px}
.hist li{display:flex;justify-content:space-between;gap:12px;padding:9px 12px;border-radius:10px;font-size:.84rem;color:var(--muted);animation:sl .4s both}
.hist li:nth-child(odd){background:rgba(255,255,255,.04)}
.hist li span:first-child{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
@keyframes sl{from{opacity:0;transform:translateX(-14px)}to{opacity:1;transform:none}}
.p{position:absolute;bottom:0;font-size:1.3rem;pointer-events:none;animation:rise 1.8s ease-out forwards}
@keyframes rise{0%{transform:translateY(0) rotate(0);opacity:1}100%{transform:translateY(-300px) rotate(360deg);opacity:0}}
footer{text-align:center;margin-top:32px;color:var(--muted);font-size:.78rem;animation:up 1s both .4s}
@media(prefers-reduced-motion:reduce){*{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}}
</style>
</head>
<body>
<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>
<div class="wrap">
  <header>
    <div class="badge __OK__"><span class="dot"></span> Flask + Neural Network</div>
    <h1>Sentiment Score Studio</h1>
    <p>Type a review to see its predicted sentiment and score, computed live by your trained ANN.</p>
  </header>

  <main class="card">
    <label for="review"><span>Enter Review</span><span id="count">0 / 2000</span></label>
    <textarea id="review" maxlength="2000" placeholder="e.g., Fast delivery and super helpful support!"></textarea>
    <div class="chips">
      <button class="chip" type="button">Fast delivery and super helpful support!</button>
      <button class="chip" type="button">Terrible quality, slow and buggy. Total waste of money.</button>
      <button class="chip" type="button">It arrived on Tuesday and works as described.</button>
    </div>
    <div class="row">
      <button class="go" id="go"><span class="spin"></span><span id="gt">Predict Sentiment</span></button>
      <button class="ghost" id="clr" type="button">Clear</button>
    </div>
    <div class="err" id="err"></div>

    <section id="out">
      <div class="top"><span>Sentiment &amp; Score Dashboard</span><small id="raw"></small></div>
      <div class="gauge">
        <svg viewBox="0 0 200 112">
          <defs><linearGradient id="gg" x1="0" x2="1"><stop offset="0" stop-color="#fb7185"/><stop offset=".5" stop-color="#fbbf24"/><stop offset="1" stop-color="#34d399"/></linearGradient></defs>
          <path class="track" d="M20 100 A80 80 0 0 1 180 100"/>
          <path class="fill" id="fill" d="M20 100 A80 80 0 0 1 180 100"/>
          <g class="needle" id="needle"><line x1="100" y1="100" x2="100" y2="34" stroke="#fff" stroke-width="3" stroke-linecap="round"/><circle cx="100" cy="100" r="6" fill="#fff"/></g>
        </svg>
      </div>
      <div class="verdict"><span class="tag" id="tag"></span></div>
      <div class="gval" style="position:static;margin-top:6px"><b id="num">0.0000</b><span>Sentiment score</span></div>
      <div class="stats">
        <div class="stat" style="animation-delay:.1s"><small>Score</small><b id="pct">0%</b></div>
        <div class="stat" style="animation-delay:.2s"><small>Words</small><b id="sw">0</b></div>
        <div class="stat" style="animation-delay:.3s"><small>Positive words</small><b id="sp">0</b></div>
        <div class="stat" style="animation-delay:.4s"><small>Negative words</small><b id="sn">0</b></div>
      </div>
      <div class="quote" id="quote"></div>
    </section>
    <ul class="hist" id="hist"></ul>
  </main>
  <footer>__STATUS__ · Deployed on Render</footer>
</div>

<script>
const $ = id => document.getElementById(id);
const ta = $('review'), go = $('go'), out = $('out'), err = $('err');
const EMOJI = {pos:'😊', neu:'😐', neg:'😞'};
let lastScore = 0;

ta.addEventListener('input', () => $('count').textContent = ta.value.length + ' / 2000');
document.querySelectorAll('.chip').forEach(c => c.onclick = () => { ta.value = c.textContent; ta.dispatchEvent(new Event('input')); ta.focus(); });
$('clr').onclick = () => { ta.value = ''; ta.dispatchEvent(new Event('input')); out.style.display = 'none'; err.textContent = ''; };
ta.addEventListener('keydown', e => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') go.click(); });

document.querySelectorAll('button').forEach(b => b.addEventListener('click', e => {
  const r = b.getBoundingClientRect(), s = Math.max(r.width, r.height), el = document.createElement('span');
  el.className = 'rip'; el.style.cssText = `width:${s}px;height:${s}px;left:${e.clientX - r.left - s/2}px;top:${e.clientY - r.top - s/2}px`;
  b.appendChild(el); setTimeout(() => el.remove(), 600);
}));

function countUp(el, from, to, dur, fmt) {
  const t0 = performance.now();
  (function tick(t) {
    const p = Math.min((t - t0) / dur, 1), e = 1 - Math.pow(1 - p, 3);
    el.textContent = fmt(from + (to - from) * e);
    if (p < 1) requestAnimationFrame(tick);
  })(t0);
}

function confetti(list) {
  list.forEach((em, i) => {
    const s = document.createElement('span'); s.className = 'p'; s.textContent = em;
    s.style.left = (8 + Math.random() * 84) + '%'; s.style.animationDelay = (i * 0.05) + 's';
    out.appendChild(s); setTimeout(() => s.remove(), 2200);
  });
}

function show(d, text) {
  out.style.display = 'block'; out.style.animation = 'none'; void out.offsetWidth; out.style.animation = '';
  $('fill').style.strokeDashoffset = 251.3;
  $('needle').style.transform = 'rotate(-90deg)';
  requestAnimationFrame(() => requestAnimationFrame(() => {
    $('fill').style.strokeDashoffset = 251.3 * (1 - d.score);
    $('needle').style.transform = `rotate(${-90 + 180 * d.score}deg)`;
  }));
  countUp($('num'), lastScore, d.score, 1200, v => v.toFixed(4));
  countUp($('pct'), lastScore * 100, d.score * 100, 1200, v => v.toFixed(1) + '%');
  lastScore = d.score;
  const tag = $('tag'); tag.className = 'tag ' + d.tag; tag.textContent = EMOJI[d.tag] + ' ' + d.sentiment;
  $('sw').textContent = d.stats.words; $('sp').textContent = d.stats.positive_words; $('sn').textContent = d.stats.negative_words;
  $('raw').textContent = 'Raw output: ' + d.raw_output;
  $('quote').textContent = '“' + text + '”';
  if (d.tag === 'pos') confetti(['🎉','✨','😊','🎊','⭐','✨','🎉','😊']);
  const li = document.createElement('li');
  const a = document.createElement('span'), b = document.createElement('span');
  a.textContent = text; b.textContent = d.sentiment + ' · ' + d.score.toFixed(2);
  b.style.color = d.tag === 'pos' ? 'var(--pos)' : d.tag === 'neg' ? 'var(--neg)' : 'var(--neu)';
  li.append(a, b); $('hist').prepend(li);
  while ($('hist').children.length > 6) $('hist').lastChild.remove();
}

go.onclick = async () => {
  const text = ta.value.trim(); err.textContent = ''; ta.classList.remove('bad');
  if (!text) { ta.classList.add('bad'); err.textContent = 'Please enter a review first.'; return; }
  go.disabled = true; go.classList.add('loading'); $('gt').textContent = 'Analyzing…';
  try {
    const r = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({review: text})});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'Prediction failed');
    await new Promise(res => setTimeout(res, 350));
    show(d, text);
  } catch (e) { err.textContent = e.message; }
  finally { go.disabled = false; go.classList.remove('loading'); $('gt').textContent = 'Predict Sentiment'; }
};
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)

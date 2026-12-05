"""
Deep Learning Predictor – Flask app for Render
-----------------------------------------------
Model : Keras Sequential regression network (10 inputs -> 8 -> 15 -> 20 -> 1)
Files : app.py, model.keras, requirements.txt

The network is tiny, so instead of installing TensorFlow (huge, slow to deploy,
too heavy for Render's free tier) the weights are read straight from the
.keras archive with h5py and the forward pass is run with NumPy.
"""
import io
import json
import math
import os
import re
import zipfile

import h5py
import numpy as np
from flask import Flask, jsonify, render_template_string, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Looks for the model next to app.py: either model.keras or your original dl_examp file.
MODEL_CANDIDATES = ["model.keras", "dl_examp", "dl_examp.pkl", "dl_examp.keras"]

# ---------------------------------------------------------------------------
# EDIT ME: give your 10 inputs real names / hints / sample values.
# ---------------------------------------------------------------------------
FEATURES = [
    {"label": f"Feature {i}", "hint": "Numeric value", "sample": 0.5}
    for i in range(1, 11)
]
APP_TITLE = "Deep Learning Predictor"
APP_SUBTITLE = "Enter your inputs and get an instant prediction from the neural network."
OUTPUT_LABEL = "Predicted value"
OUTPUT_DECIMALS = 4
# If you scaled the data during training (StandardScaler etc.), put the values here:
# FEATURE_MEAN = [..10 numbers..]; FEATURE_STD = [..10 numbers..]
FEATURE_MEAN = None
FEATURE_STD = None
# ---------------------------------------------------------------------------

app = Flask(__name__)


def _natural_key(path):
    """'dense_10' sorts after 'dense_2'; 'dense' sorts first."""
    m = re.search(r"([^/]+?)(?:_(\d+))?/vars/0$", path)
    return (m.group(1), int(m.group(2) or 0)) if m else (path, 0)


def find_model_bytes():
    """Return the .keras zip archive bytes (also works on the pickled dl_examp file,
    without unpickling it: the archive is embedded inside and found by its ZIP header)."""
    searched = []
    for d in (BASE_DIR, os.getcwd()):
        for name in MODEL_CANDIDATES:
            p = os.path.join(d, name)
            searched.append(p)
            if os.path.isfile(p):
                data = open(p, "rb").read()
                i = data.find(b"PK\x03\x04")
                if i >= 0:
                    return data[i:]
    raise FileNotFoundError(
        "Model file not found. Add model.keras (or dl_examp) to the same folder as app.py "
        "and push it to GitHub. Looked in: " + ", ".join(searched)
    )


def load_dense_layers():
    """Read (kernel, bias) pairs for every Dense layer, in network order."""
    with zipfile.ZipFile(io.BytesIO(find_model_bytes())) as z:
        weights_bytes = z.read("model.weights.h5")
        config = json.loads(z.read("config.json"))

    kernels, biases = {}, {}
    with h5py.File(io.BytesIO(weights_bytes), "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and name.startswith("layers/") and name.endswith(("vars/0", "vars/1")):
                arr = np.array(obj, dtype=np.float64)
                if name.endswith("vars/0") and arr.ndim == 2:
                    kernels[name] = arr
                elif name.endswith("vars/1") and arr.ndim == 1:
                    biases[name[:-1] + "0"] = arr
        f.visititems(visit)

    ordered = sorted(kernels, key=_natural_key)
    layers = [(kernels[k], biases[k]) for k in ordered]

    # Activations come from config.json (same order as Dense layers)
    acts = [
        l["config"].get("activation", "linear")
        for l in config["config"]["layers"]
        if l["class_name"] == "Dense"
    ]
    in_dim = config["config"]["build_input_shape"][-1]

    # sanity check: shapes must chain together
    dim = in_dim
    for k, b in layers:
        if k.shape[0] != dim or b.shape[0] != k.shape[1]:
            raise RuntimeError("Unexpected weight layout in model file.")
        dim = k.shape[1]
    if len(acts) != len(layers):
        raise RuntimeError("Layer count mismatch between config and weights.")
    return layers, acts, in_dim


LAYERS, ACTS, N_INPUTS = load_dense_layers()
if len(FEATURES) != N_INPUTS:
    raise RuntimeError(f"Model expects {N_INPUTS} inputs but FEATURES has {len(FEATURES)}.")

_ACTIVATIONS = {
    "relu": lambda x: np.maximum(x, 0),
    "linear": lambda x: x,
    "sigmoid": lambda x: 1 / (1 + np.exp(-x)),
    "tanh": np.tanh,
}


def predict(values):
    x = np.asarray(values, dtype=np.float64).reshape(1, -1)
    if FEATURE_MEAN is not None and FEATURE_STD is not None:
        x = (x - np.asarray(FEATURE_MEAN)) / np.asarray(FEATURE_STD)
    for (k, b), act in zip(LAYERS, ACTS):
        x = _ACTIVATIONS[act](x @ k + b)
    return float(x[0, 0])


@app.route("/")
def index():
    return render_template_string(
        PAGE,
        features=FEATURES,
        title=APP_TITLE,
        subtitle=APP_SUBTITLE,
        output_label=OUTPUT_LABEL,
        decimals=OUTPUT_DECIMALS,
        n_params=sum(k.size + b.size for k, b in LAYERS),
        arch=" → ".join([str(N_INPUTS)] + [str(k.shape[1]) for k, _ in LAYERS]),
    )


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json(silent=True) or {}
    vals = data.get("values")
    if not isinstance(vals, list) or len(vals) != N_INPUTS:
        return jsonify(error=f"Please provide exactly {N_INPUTS} values."), 400
    try:
        vals = [float(v) for v in vals]
    except (TypeError, ValueError):
        return jsonify(error="All inputs must be numbers."), 400
    if not all(math.isfinite(v) for v in vals):
        return jsonify(error="Inputs must be finite numbers."), 400
    return jsonify(prediction=predict(vals))


@app.route("/health")
def health():
    return jsonify(status="ok")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
:root{
  --bg1:#0b1026; --bg2:#141b3d; --card:rgba(255,255,255,.07); --border:rgba(255,255,255,.14);
  --text:#e9ecff; --muted:#9aa4d4; --accent:#6c7bff; --accent2:#22d3c5; --danger:#ff6b81;
}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{
  font-family:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;color:var(--text);
  min-height:100vh;background:linear-gradient(135deg,var(--bg1),var(--bg2),#0e2a4a);
  background-size:300% 300%;animation:bgShift 18s ease infinite;overflow-x:hidden;
}
@keyframes bgShift{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
.blob{position:fixed;border-radius:50%;filter:blur(80px);opacity:.35;z-index:0;pointer-events:none}
.b1{width:420px;height:420px;background:var(--accent);top:-120px;left:-100px;animation:float 14s ease-in-out infinite}
.b2{width:360px;height:360px;background:var(--accent2);bottom:-120px;right:-80px;animation:float 17s ease-in-out infinite reverse}
.b3{width:260px;height:260px;background:#a855f7;top:45%;left:55%;animation:float 20s ease-in-out infinite}
@keyframes float{0%,100%{transform:translate(0,0) scale(1)}33%{transform:translate(40px,-30px) scale(1.1)}66%{transform:translate(-30px,40px) scale(.95)}}
.wrap{position:relative;z-index:1;max-width:1100px;margin:0 auto;padding:48px 20px 64px}
header{text-align:center;margin-bottom:36px;animation:fadeUp .8s both}
.badge{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border:1px solid var(--border);border-radius:999px;
  background:var(--card);backdrop-filter:blur(10px);font-size:.78rem;color:var(--muted);letter-spacing:.04em;text-transform:uppercase}
.dot{width:8px;height:8px;border-radius:50%;background:var(--accent2);box-shadow:0 0 0 0 rgba(34,211,197,.7);animation:pulse 2s infinite}
@keyframes pulse{70%{box-shadow:0 0 0 10px rgba(34,211,197,0)}100%{box-shadow:0 0 0 0 rgba(34,211,197,0)}}
h1{font-size:clamp(2rem,5vw,3.2rem);font-weight:700;margin:18px 0 10px;letter-spacing:-.02em;
  background:linear-gradient(90deg,#fff,#b9c2ff 40%,var(--accent2));-webkit-background-clip:text;background-clip:text;color:transparent}
header p{color:var(--muted);max-width:560px;margin:0 auto;line-height:1.6}
.grid{display:grid;grid-template-columns:1.6fr 1fr;gap:24px}
@media(max-width:860px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--border);border-radius:22px;padding:28px;backdrop-filter:blur(18px);
  -webkit-backdrop-filter:blur(18px);box-shadow:0 20px 50px rgba(0,0,0,.35);animation:fadeUp .8s both}
.card.right{animation-delay:.15s}
@keyframes fadeUp{from{opacity:0;transform:translateY(24px)}to{opacity:1;transform:none}}
.card h2{font-size:1.05rem;font-weight:600;margin-bottom:20px;display:flex;align-items:center;gap:10px}
.card h2 span{width:4px;height:18px;border-radius:4px;background:linear-gradient(var(--accent),var(--accent2))}
.fields{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}
@media(max-width:520px){.fields{grid-template-columns:1fr}}
.field{position:relative;opacity:0;animation:fadeUp .6s forwards}
.field label{display:block;font-size:.76rem;color:var(--muted);margin-bottom:6px;font-weight:500}
.field input{width:100%;padding:13px 14px;border-radius:12px;border:1px solid var(--border);background:rgba(8,12,34,.55);
  color:var(--text);font:inherit;font-size:.95rem;outline:none;transition:border .25s,box-shadow .25s,transform .25s}
.field input:hover{border-color:rgba(255,255,255,.3)}
.field input:focus{border-color:var(--accent);box-shadow:0 0 0 4px rgba(108,123,255,.22);transform:translateY(-2px)}
.field input.invalid{border-color:var(--danger);animation:shake .35s}
@keyframes shake{25%{transform:translateX(-5px)}75%{transform:translateX(5px)}}
.actions{display:flex;gap:12px;margin-top:26px;flex-wrap:wrap}
button{font:inherit;cursor:pointer;border:none;border-radius:12px;padding:14px 22px;font-weight:600;transition:transform .2s,box-shadow .3s,background .3s;position:relative;overflow:hidden}
.primary{flex:1;min-width:160px;color:#fff;background:linear-gradient(90deg,var(--accent),#8b5cf6 55%,var(--accent2));background-size:200% 100%;
  box-shadow:0 10px 28px rgba(108,123,255,.4)}
.primary:hover{transform:translateY(-2px);background-position:100% 0;box-shadow:0 14px 34px rgba(108,123,255,.55)}
.primary:active{transform:scale(.98)}
.primary[disabled]{opacity:.7;cursor:progress}
.ghost{background:transparent;color:var(--text);border:1px solid var(--border)}
.ghost:hover{background:rgba(255,255,255,.08);transform:translateY(-2px)}
.ripple{position:absolute;border-radius:50%;background:rgba(255,255,255,.45);transform:scale(0);animation:rip .6s linear;pointer-events:none}
@keyframes rip{to{transform:scale(4);opacity:0}}
.spinner{display:none;width:16px;height:16px;border:2px solid rgba(255,255,255,.4);border-top-color:#fff;border-radius:50%;
  animation:spin .7s linear infinite;margin-right:8px;vertical-align:-3px}
.loading .spinner{display:inline-block}
@keyframes spin{to{transform:rotate(360deg)}}
.result{text-align:center;padding:10px 0 4px}
.ring{position:relative;width:200px;height:200px;margin:6px auto 18px}
.ring svg{width:100%;height:100%;transform:rotate(-90deg)}
.ring circle{fill:none;stroke-width:10;stroke-linecap:round}
.ring .track{stroke:rgba(255,255,255,.1)}
.ring .bar{stroke:url(#g);stroke-dasharray:540;stroke-dashoffset:540;transition:stroke-dashoffset 1.2s cubic-bezier(.2,.8,.2,1)}
.ring.spin svg{animation:spin 1.4s linear infinite}
.ring .center{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.value{font-size:2.1rem;font-weight:700;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.value.pop{animation:pop .5s}
@keyframes pop{0%{transform:scale(.8);opacity:.4}60%{transform:scale(1.1)}100%{transform:scale(1);opacity:1}}
.lbl{color:var(--muted);font-size:.8rem;margin-top:4px}
.err{color:var(--danger);font-size:.85rem;min-height:20px;margin-top:6px}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:22px}
.stat{padding:14px;border-radius:14px;background:rgba(8,12,34,.45);border:1px solid var(--border);text-align:left;transition:transform .25s}
.stat:hover{transform:translateY(-3px)}
.stat b{display:block;font-size:.95rem}
.stat small{color:var(--muted);font-size:.72rem;text-transform:uppercase;letter-spacing:.05em}
.history{margin-top:22px;list-style:none;max-height:170px;overflow:auto}
.history li{display:flex;justify-content:space-between;padding:10px 12px;border-radius:10px;font-size:.85rem;color:var(--muted);
  animation:slideIn .4s both}
.history li:nth-child(odd){background:rgba(255,255,255,.04)}
.history li b{color:var(--text);font-variant-numeric:tabular-nums}
@keyframes slideIn{from{opacity:0;transform:translateX(-14px)}to{opacity:1;transform:none}}
footer{text-align:center;margin-top:40px;color:var(--muted);font-size:.78rem;animation:fadeUp 1s both .4s}
@media (prefers-reduced-motion:reduce){*{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}}
</style>
</head>
<body>
<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>
<div class="wrap">
  <header>
    <div class="badge"><span class="dot"></span> Neural network · live inference</div>
    <h1>{{ title }}</h1>
    <p>{{ subtitle }}</p>
  </header>

  <div class="grid">
    <section class="card">
      <h2><span></span>Input features</h2>
      <div class="fields" id="fields">
        {% for f in features %}
        <div class="field" style="animation-delay:{{ 0.25 + loop.index0 * 0.06 }}s">
          <label for="f{{ loop.index0 }}">{{ f.label }}</label>
          <input type="number" step="any" id="f{{ loop.index0 }}" placeholder="{{ f.hint }}" data-sample="{{ f.sample }}" inputmode="decimal">
        </div>
        {% endfor %}
      </div>
      <div class="actions">
        <button class="primary" id="go"><span class="spinner"></span><span id="goText">Predict</span></button>
        <button class="ghost" id="sample" type="button">Fill sample</button>
        <button class="ghost" id="reset" type="button">Reset</button>
      </div>
      <div class="err" id="err"></div>
    </section>

    <aside class="card right">
      <h2><span></span>Result</h2>
      <div class="result">
        <div class="ring" id="ring">
          <svg viewBox="0 0 200 200">
            <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0" stop-color="#6c7bff"/><stop offset="1" stop-color="#22d3c5"/></linearGradient></defs>
            <circle class="track" cx="100" cy="100" r="86"/>
            <circle class="bar" id="bar" cx="100" cy="100" r="86"/>
          </svg>
          <div class="center"><div class="value" id="value">—</div><div class="lbl">{{ output_label }}</div></div>
        </div>
      </div>
      <div class="stats">
        <div class="stat"><small>Architecture</small><b>{{ arch }}</b></div>
        <div class="stat"><small>Parameters</small><b>{{ n_params }}</b></div>
      </div>
      <ul class="history" id="history"></ul>
    </aside>
  </div>
  <footer>Built with Flask &amp; NumPy · Deployed on Render</footer>
</div>

<script>
const DEC = {{ decimals }};
const inputs = [...document.querySelectorAll('#fields input')];
const go = document.getElementById('go'), goText = document.getElementById('goText');
const err = document.getElementById('err'), val = document.getElementById('value');
const ring = document.getElementById('ring'), bar = document.getElementById('bar');
const hist = document.getElementById('history');
let last = 0;

function ripple(e){
  const b = e.currentTarget, r = b.getBoundingClientRect(), s = Math.max(r.width, r.height);
  const el = document.createElement('span'); el.className = 'ripple';
  el.style.cssText = `width:${s}px;height:${s}px;left:${e.clientX-r.left-s/2}px;top:${e.clientY-r.top-s/2}px`;
  b.appendChild(el); setTimeout(() => el.remove(), 600);
}
document.querySelectorAll('button').forEach(b => b.addEventListener('click', ripple));

function countUp(to){
  const from = last, t0 = performance.now(), dur = 1100;
  (function tick(t){
    const p = Math.min((t - t0) / dur, 1), e = 1 - Math.pow(1 - p, 3);
    val.textContent = (from + (to - from) * e).toFixed(DEC);
    if (p < 1) requestAnimationFrame(tick);
  })(t0);
  last = to;
  val.classList.remove('pop'); void val.offsetWidth; val.classList.add('pop');
  const fill = 1 - Math.min(Math.abs(Math.tanh(to / 10)), 1);   // purely decorative gauge
  bar.style.strokeDashoffset = 540 * Math.max(fill, .08);
}

document.getElementById('sample').onclick = () => inputs.forEach((i, n) => setTimeout(() => i.value = i.dataset.sample, n * 40));
document.getElementById('reset').onclick = () => {
  inputs.forEach(i => { i.value = ''; i.classList.remove('invalid'); });
  err.textContent = ''; val.textContent = '—'; last = 0; bar.style.strokeDashoffset = 540;
};
inputs.forEach(i => i.addEventListener('keydown', e => { if (e.key === 'Enter') go.click(); }));

go.onclick = async () => {
  err.textContent = '';
  let ok = true;
  inputs.forEach(i => {
    const bad = i.value.trim() === '' || !isFinite(Number(i.value));
    i.classList.toggle('invalid', bad); if (bad) ok = false;
  });
  if (!ok) { err.textContent = 'Please fill in every field with a valid number.'; return; }

  go.disabled = true; go.classList.add('loading'); goText.textContent = 'Predicting…'; ring.classList.add('spin');
  try {
    const res = await fetch('/predict', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({values: inputs.map(i => Number(i.value))})});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Prediction failed');
    await new Promise(r => setTimeout(r, 450));
    ring.classList.remove('spin'); countUp(data.prediction);
    const li = document.createElement('li');
    li.innerHTML = `<span>${new Date().toLocaleTimeString()}</span><b>${data.prediction.toFixed(DEC)}</b>`;
    hist.prepend(li);
  } catch (e) {
    ring.classList.remove('spin'); err.textContent = e.message;
  } finally {
    go.disabled = false; go.classList.remove('loading'); goText.textContent = 'Predict';
  }
};
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)

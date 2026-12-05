"""
Credit Balance Predictor - Flask app for Render
----------------------------------------------------
Model : Keras Sequential regression ANN (10 -> 8 -> 15 -> 20 -> 1), pickled file.
Files : app.py, requirements.txt, the model file (dl_examp*, *.pkl, *.keras)
        optional: scaler.json (only if you scaled data when training, see README below)

No TensorFlow needed: weights are read from the model archive with h5py and the
forward pass runs in NumPy (small, fast deploy; fits Render's free tier).
"""
import io
import json
import math
import os
import re
import zipfile

import numpy as np
from flask import Flask, jsonify, request

try:
    import h5py
except Exception:
    h5py = None

# =============================================================================
# EDIT THIS BLOCK TO MATCH YOUR NOTEBOOK
#   - The ORDER of FEATURES must be exactly the column order used in training.
#   - TARGET_NAME / CURRENCY control how the result is shown.
# =============================================================================
APP_TITLE = "Credit Balance Predictor"
TARGET_NAME = "Predicted Balance"
CURRENCY = "$"

# kind: money | int | choice.  For choice, "value" is the number the model was trained on.
# Defaults assume sklearn LabelEncoder-style codes (alphabetical): Student/Married No=0 Yes=1,
# Ethnicity African American=0 Asian=1 Caucasian=2.  GENDER is the one most likely to need a
# swap: if you encoded Female=0, Male=1, just swap the two "value" numbers below.
YES_NO = [{"label": "No", "value": 0}, {"label": "Yes", "value": 1}]
FEATURES = [
    {"key": "Income",    "label": "Income",           "group": "Credit profile", "kind": "money", "min": 0,  "max": 500,   "step": 0.001, "sample": 45,   "hint": "Annual income in $1000s (e.g. 45 = $45,000)"},
    {"key": "Limit",     "label": "Credit Limit",     "group": "Credit profile", "kind": "money", "min": 0,  "max": 50000, "step": 1,     "sample": 4500, "hint": "Credit limit"},
    {"key": "Rating",    "label": "Credit Rating",    "group": "Credit profile", "kind": "int",   "min": 0,  "max": 2000,  "step": 1,     "sample": 340,  "hint": "Credit rating score"},
    {"key": "Cards",     "label": "Number of Cards",  "group": "Credit profile", "kind": "int",   "min": 0,  "max": 15,    "step": 1,     "sample": 3,    "hint": "Credit cards held"},
    {"key": "Age",       "label": "Age",              "group": "Personal",       "kind": "int",   "min": 18, "max": 100,   "step": 1,     "sample": 55,   "hint": "Age in years"},
    {"key": "Education", "label": "Education (years)", "group": "Personal",      "kind": "int",   "min": 0,  "max": 25,    "step": 1,     "sample": 14,   "hint": "Years of education"},
    {"key": "Gender",    "label": "Gender",           "group": "Personal",       "kind": "choice", "sample": 1, "hint": "Encoded as in training",
        "options": [{"label": "Male", "value": 0}, {"label": "Female", "value": 1}]},
    {"key": "Student",   "label": "Student",          "group": "Status",         "kind": "choice", "sample": 0, "hint": "Is the customer a student?", "options": YES_NO},
    {"key": "Married",   "label": "Married",          "group": "Status",         "kind": "choice", "sample": 1, "hint": "Marital status", "options": YES_NO},
    {"key": "Ethnicity", "label": "Ethnicity",        "group": "Personal",       "kind": "choice", "sample": 2, "hint": "Encoded as in training",
        "options": [{"label": "African American", "value": 0}, {"label": "Asian", "value": 1}, {"label": "Caucasian", "value": 2}]},
]
PRESETS = {
    "Typical customer": dict(Income=45,  Limit=4500,  Rating=340, Cards=3, Age=55, Education=14, Gender=1, Student=0, Married=1, Ethnicity=2),
    "Student":          dict(Income=25,  Limit=3000,  Rating=250, Cards=2, Age=24, Education=15, Gender=0, Student=1, Married=0, Ethnicity=1),
    "High earner":      dict(Income=120, Limit=11000, Rating=800, Cards=4, Age=45, Education=17, Gender=1, Student=0, Married=1, Ethnicity=2),
}
# =============================================================================
# README - scaling. If you used StandardScaler/MinMaxScaler in your notebook the
# model expects scaled inputs. Create scaler.json next to app.py:
#   {"mean": [10 numbers], "std": [10 numbers], "target_mean": 0, "target_std": 1}
# (target_* only if you also scaled the target). Without it, raw values are used.
# =============================================================================

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
N_INPUTS = len(FEATURES)
MODEL_CANDIDATES = [os.environ.get("MODEL_PATH", ""), "model.keras", "dl_examp", "model.pkl", "dl_examp.pkl"]


# ---------------------------------------------------------------- model loading
def _natural_key(path):
    m = re.search(r"([^/]+?)(?:_(\d+))?/vars/0$", path)
    return (m.group(1), int(m.group(2) or 0)) if m else (path, 0)


def _find_archive():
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
                i = data.find(b"PK\x03\x04")      # embedded .keras archive, found without unpickling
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
    acts = [l["config"].get("activation", "linear") for l in config["config"]["layers"] if l["class_name"] == "Dense"]
    dim = config["config"]["build_input_shape"][-1]
    for k, b in layers:
        if k.shape[0] != dim or b.shape[0] != k.shape[1]:
            raise RuntimeError("Unexpected weight layout in model file.")
        dim = k.shape[1]
    if len(acts) != len(layers):
        raise RuntimeError("Layer count mismatch between config and weights.")
    if config["config"]["build_input_shape"][-1] != N_INPUTS:
        raise RuntimeError(f"Model expects {config['config']['build_input_shape'][-1]} inputs, FEATURES has {N_INPUTS}.")
    return layers, acts, os.path.basename(path)


def load_scaler():
    p = os.path.join(BASE_DIR, "scaler.json")
    if not os.path.isfile(p):
        return None
    s = json.load(open(p))
    if len(s["mean"]) != N_INPUTS or len(s["std"]) != N_INPUTS:
        raise RuntimeError("scaler.json must hold 10 values each for mean and std.")
    return s


try:
    LAYERS, ACTS, _name = load_model()
    SCALER = load_scaler()
    MODEL_OK = True
    MODEL_STATUS = f"Neural network loaded from '{_name}'" + (" · scaler.json applied" if SCALER else "")
except Exception as exc:
    LAYERS, ACTS, SCALER, MODEL_OK = None, None, None, False
    MODEL_STATUS = f"Model not loaded: {exc}"
    print(MODEL_STATUS, flush=True)

_ACT = {"relu": lambda x: np.maximum(x, 0), "linear": lambda x: x,
        "sigmoid": lambda x: 1 / (1 + np.exp(-x)), "tanh": np.tanh}


def predict(values):
    x = np.asarray(values, dtype=np.float64).reshape(1, -1)
    if SCALER:
        x = (x - np.asarray(SCALER["mean"])) / np.asarray(SCALER["std"])
    for (k, b), act in zip(LAYERS, ACTS):
        x = _ACT[act](x @ k + b)
    y = float(np.squeeze(x))
    if SCALER and "target_std" in SCALER:
        y = y * SCALER["target_std"] + SCALER.get("target_mean", 0.0)
    return y


# ---------------------------------------------------------------------- routes
@app.route("/")
def home():
    cfg = {"features": FEATURES, "presets": PRESETS, "currency": CURRENCY, "target": TARGET_NAME, "ok": MODEL_OK}
    return (PAGE.replace("__CFG__", json.dumps(cfg).replace("</", "<\\/"))
                .replace("__TITLE__", APP_TITLE)
                .replace("__STATUS__", MODEL_STATUS)
                .replace("__OK__", "ok" if MODEL_OK else "bad"))


@app.route("/predict", methods=["POST"])
def predict_route():
    if not MODEL_OK:
        return jsonify(error="The model is not loaded on the server. " + MODEL_STATUS), 503
    vals = (request.get_json(silent=True) or {}).get("values")
    if not isinstance(vals, list) or len(vals) != N_INPUTS:
        return jsonify(error=f"Please provide exactly {N_INPUTS} values."), 400
    try:
        vals = [float(v) for v in vals]
    except (TypeError, ValueError):
        return jsonify(error="All inputs must be numbers."), 400
    if not all(math.isfinite(v) for v in vals):
        return jsonify(error="Inputs must be finite numbers."), 400
    for v, f in zip(vals, FEATURES):
        if f["kind"] == "choice":
            if v not in [o["value"] for o in f["options"]]:
                return jsonify(error=f"Invalid choice for {f['label']}."), 400
        elif v < f["min"] or v > f["max"]:
            return jsonify(error=f"{f['label']} must be between {f['min']} and {f['max']}."), 400
    return jsonify(prediction=predict(vals))


@app.route("/health")
def health():
    return jsonify(status="ok", model_loaded=MODEL_OK)


# -------------------------------------------------------------------------- UI
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Outfit:wght@600;700;800&family=Space+Mono:wght@400;700&display=swap" rel="stylesheet">
<style>
:root{--bg1:#06101e;--bg2:#0b2540;--glass:rgba(255,255,255,.065);--line:rgba(255,255,255,.13);--text:#ecf6ff;--muted:#8fa9c4;
  --em:#10d9a0;--gold:#f5c451;--sky:#38bdf8;--bad:#fb7185}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--text);min-height:100vh;
  background:linear-gradient(135deg,var(--bg1),var(--bg2),#06322f);background-size:300% 300%;animation:bg 22s ease infinite;overflow-x:hidden}
@keyframes bg{0%,100%{background-position:0 50%}50%{background-position:100% 50%}}
.blob{position:fixed;border-radius:50%;filter:blur(95px);opacity:.3;pointer-events:none;z-index:0}
.b1{width:440px;height:440px;background:var(--em);top:-150px;left:-130px;animation:fl 16s ease-in-out infinite}
.b2{width:400px;height:400px;background:var(--sky);bottom:-150px;right:-110px;animation:fl 19s ease-in-out infinite reverse}
.b3{width:240px;height:240px;background:var(--gold);top:55%;left:48%;opacity:.16;animation:fl 24s ease-in-out infinite}
@keyframes fl{0%,100%{transform:translate(0,0) scale(1)}33%{transform:translate(40px,-30px) scale(1.1)}66%{transform:translate(-30px,40px) scale(.95)}}
.wrap{position:relative;z-index:1;max-width:1120px;margin:0 auto;padding:42px 18px 56px}
@keyframes up{from{opacity:0;transform:translateY(26px)}to{opacity:1;transform:none}}
header{text-align:center;margin-bottom:32px;animation:up .8s both}
.badge{display:inline-flex;gap:8px;align-items:center;padding:6px 14px;border:1px solid var(--line);border-radius:999px;background:var(--glass);
  backdrop-filter:blur(10px);color:var(--muted);font-size:.74rem;letter-spacing:.06em;text-transform:uppercase}
.dot{width:8px;height:8px;border-radius:50%;background:var(--em);animation:pulse 2s infinite}
.bad .dot{background:var(--bad);animation:none}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(16,217,160,.65)}70%,100%{box-shadow:0 0 0 10px rgba(16,217,160,0)}}
h1{font-family:'Outfit',sans-serif;font-size:clamp(2rem,5.5vw,3.2rem);font-weight:800;margin:18px 0 10px;letter-spacing:-.02em;
  background:linear-gradient(90deg,#fff,#a7f3d0 45%,var(--gold));-webkit-background-clip:text;background-clip:text;color:transparent}
header p{color:var(--muted);max-width:560px;margin:0 auto;line-height:1.6}
.layout{display:grid;grid-template-columns:1.35fr 1fr;gap:24px;align-items:start}
@media(max-width:900px){.layout{grid-template-columns:1fr}}
.panel{background:var(--glass);border:1px solid var(--line);border-radius:24px;padding:26px;backdrop-filter:blur(18px);
  -webkit-backdrop-filter:blur(18px);box-shadow:0 24px 60px rgba(0,0,0,.4);animation:up .8s both .12s}
.side{position:sticky;top:18px;animation:up .8s both .25s}
@media(max-width:900px){.side{position:static}}
.presets{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:6px}
.presets span{color:var(--muted);font-size:.8rem;align-self:center;margin-right:2px}
.chip{border:1px solid var(--line);background:transparent;color:var(--muted);padding:7px 14px;border-radius:999px;font:inherit;font-size:.8rem;cursor:pointer;transition:.2s}
.chip:hover{color:var(--text);background:rgba(255,255,255,.09);transform:translateY(-2px)}
.grp{margin-top:22px}
.grp h3{font-family:'Outfit';font-size:.98rem;display:flex;align-items:center;gap:10px;margin-bottom:14px}
.grp h3 i{width:4px;height:17px;border-radius:4px;background:linear-gradient(var(--em),var(--gold))}
.fields{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}
@media(max-width:560px){.fields{grid-template-columns:1fr}}
.f{opacity:0;animation:up .55s forwards}
.f label{display:flex;justify-content:space-between;font-size:.76rem;color:var(--muted);margin-bottom:6px;font-weight:500}
.f label b{color:var(--gold);font-variant-numeric:tabular-nums}
.inp{position:relative}
.inp em{position:absolute;left:13px;top:50%;transform:translateY(-50%);color:var(--muted);font-style:normal;font-size:.92rem}
.inp.m input{padding-left:28px}
input[type=number]{width:100%;padding:12px 13px;border-radius:12px;border:1px solid var(--line);background:rgba(4,12,26,.6);color:var(--text);
  font:inherit;font-size:.95rem;outline:none;transition:.25s}
input[type=number]:focus{border-color:var(--em);box-shadow:0 0 0 4px rgba(16,217,160,.2);transform:translateY(-2px)}
input.invalid{border-color:var(--bad)!important;animation:shake .35s}
@keyframes shake{25%{transform:translateX(-5px)}75%{transform:translateX(5px)}}
input[type=range]{width:100%;height:42px;accent-color:var(--em);cursor:pointer;background:transparent}
.f.wide{grid-column:1/-1}
.seg{display:flex;gap:6px;flex-wrap:wrap;padding:4px;border-radius:13px;background:rgba(4,12,26,.6);border:1px solid var(--line)}
.pill{flex:1;padding:9px 12px;border-radius:10px;background:transparent;color:var(--muted);font-size:.86rem;font-weight:600;border:none;white-space:nowrap}
.pill:hover{color:var(--text);background:rgba(255,255,255,.07)}
.pill.on{color:#04231c;background:linear-gradient(90deg,var(--em),#6ee7b7);box-shadow:0 6px 16px rgba(16,217,160,.3)}
.m.wide{grid-column:1/-1}
.f small{display:block;color:#6d87a3;font-size:.68rem;margin-top:4px}
.row{display:flex;gap:12px;margin-top:26px;flex-wrap:wrap}
button{font:inherit;cursor:pointer;border:none;border-radius:14px;padding:14px 24px;font-weight:700;position:relative;overflow:hidden;transition:.25s}
.go{flex:1;min-width:190px;color:#04231c;background:linear-gradient(90deg,var(--em),#6ee7b7 50%,var(--gold));background-size:200% 100%;
  box-shadow:0 12px 30px rgba(16,217,160,.35);font-family:'Outfit',sans-serif;font-size:1.02rem}
.go:hover{transform:translateY(-2px);background-position:100% 0}
.go:active{transform:scale(.98)}
.go[disabled]{opacity:.75;cursor:progress}
.ghost{background:transparent;color:var(--text);border:1px solid var(--line)}
.ghost:hover{background:rgba(255,255,255,.08);transform:translateY(-2px)}
.rip{position:absolute;border-radius:50%;background:rgba(255,255,255,.5);transform:scale(0);animation:rp .6s linear;pointer-events:none}
@keyframes rp{to{transform:scale(4);opacity:0}}
.spin{display:none;width:16px;height:16px;border:2px solid rgba(4,35,28,.35);border-top-color:#04231c;border-radius:50%;animation:sp .7s linear infinite;margin-right:8px;vertical-align:-3px}
.loading .spin{display:inline-block}
@keyframes sp{to{transform:rotate(360deg)}}
.err{color:var(--bad);font-size:.86rem;min-height:20px;margin-top:10px}
.scene{perspective:1000px}
.cc{position:relative;aspect-ratio:1.586;border-radius:22px;padding:24px;color:#fff;overflow:hidden;
  background:linear-gradient(135deg,#0d9488 0%,#0f766e 35%,#0b3b5e 100%);box-shadow:0 30px 60px -12px rgba(0,0,0,.6),inset 0 0 0 1px rgba(255,255,255,.18);
  transform-style:preserve-3d;transition:transform .15s ease-out;display:flex;flex-direction:column;justify-content:space-between}
.cc::before{content:"";position:absolute;inset:-40%;background:linear-gradient(115deg,transparent 40%,rgba(255,255,255,.28) 50%,transparent 60%);
  animation:shine 5s ease-in-out infinite}
@keyframes shine{0%{transform:translateX(-60%)}60%,100%{transform:translateX(60%)}}
.cc.pulse{animation:cardpop .7s}
@keyframes cardpop{0%{transform:scale(.96)}50%{transform:scale(1.03)}100%{transform:scale(1)}}
.cc-top{display:flex;justify-content:space-between;align-items:center;position:relative}
.chipc{width:46px;height:34px;border-radius:7px;background:linear-gradient(135deg,#fde68a,#f5c451 55%,#d89b1d);box-shadow:inset 0 0 0 1px rgba(0,0,0,.18)}
.brand{font-family:'Outfit';font-weight:800;letter-spacing:.04em;opacity:.9}
.lbl{font-size:.68rem;letter-spacing:.14em;text-transform:uppercase;opacity:.75;position:relative}
.amt{font-family:'Outfit';font-weight:800;font-size:clamp(1.9rem,6vw,2.7rem);letter-spacing:-.01em;font-variant-numeric:tabular-nums;position:relative;line-height:1.1}
.num{font-family:'Space Mono',monospace;letter-spacing:.15em;font-size:.95rem;opacity:.85;position:relative}
.metrics{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:20px}
.m{padding:14px;border-radius:14px;background:var(--glass);border:1px solid var(--line);transition:.25s}
.m:hover{transform:translateY(-3px)}
.m small{display:block;color:var(--muted);font-size:.68rem;text-transform:uppercase;letter-spacing:.06em;margin-bottom:5px}
.m b{font-family:'Outfit';font-size:1.2rem}
.meter{height:9px;border-radius:99px;background:rgba(255,255,255,.1);overflow:hidden;margin-top:9px}
.meter div{height:100%;width:0;border-radius:99px;background:linear-gradient(90deg,var(--em),var(--gold),var(--bad));transition:width 1.2s cubic-bezier(.2,.8,.2,1)}
.hist{list-style:none;margin-top:16px}
.hist li{display:flex;justify-content:space-between;padding:9px 12px;border-radius:10px;font-size:.84rem;color:var(--muted);animation:sl .4s both}
.hist li:nth-child(odd){background:rgba(255,255,255,.04)}
.hist li b{color:var(--text);font-variant-numeric:tabular-nums}
@keyframes sl{from{opacity:0;transform:translateX(-14px)}to{opacity:1;transform:none}}
footer{text-align:center;margin-top:34px;color:var(--muted);font-size:.78rem;animation:up 1s both .4s}
@media(prefers-reduced-motion:reduce){*{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}}
</style>
</head>
<body>
<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>
<div class="wrap">
  <header>
    <div class="badge __OK__"><span class="dot"></span> Deep learning · live regression</div>
    <h1>__TITLE__</h1>
    <p>Enter a customer's profile and the neural network predicts their credit card balance instantly.</p>
  </header>

  <div class="layout">
    <section class="panel">
      <div class="presets" id="presets"><span>Quick fill:</span></div>
      <div id="groups"></div>
      <div class="row">
        <button class="go" id="go"><span class="spin"></span><span id="gt">Predict</span></button>
        <button class="ghost" id="reset" type="button">Reset</button>
      </div>
      <div class="err" id="err"></div>
    </section>

    <aside class="side">
      <div class="scene"><div class="cc" id="cc">
        <div class="cc-top"><div class="chipc"></div><div class="brand">CREDIT CARD</div></div>
        <div><div class="lbl" id="tgt"></div><div class="amt" id="amt">—</div></div>
        <div class="num">••••  ••••  ••••  4821</div>
      </div></div>
      <div class="metrics">
        <div class="m"><small>Available credit</small><b id="avail">—</b></div>
        <div class="m"><small>Raw model output</small><b id="raw">—</b></div>
        <div class="m wide"><small>Credit utilization · <span id="ustat">balance ÷ limit</span></small><b id="m2">—</b><div class="meter"><div id="bar"></div></div></div>
      </div>
      <ul class="hist" id="hist"></ul>
    </aside>
  </div>
  <footer>__STATUS__ · Deployed on Render</footer>
</div>

<script>
const CFG = __CFG__;
const $ = id => document.getElementById(id);
const fmt = (v, d = 2) => CFG.currency + v.toLocaleString(undefined, {minimumFractionDigits: d, maximumFractionDigits: d});
$('tgt').textContent = CFG.target;

// build form grouped by section
const groups = {};
CFG.features.forEach((f, i) => (groups[f.group] = groups[f.group] || []).push([f, i]));
const els = [];
Object.entries(groups).forEach(([g, list]) => {
  const sec = document.createElement('div'); sec.className = 'grp';
  sec.innerHTML = `<h3><i></i>${g}</h3><div class="fields"></div>`;
  const box = sec.querySelector('.fields');
  list.forEach(([f, i]) => {
    const d = document.createElement('div'); d.className = 'f'; d.style.animationDelay = (0.2 + i * 0.06) + 's';
    const id = 'f' + i;
    if (f.kind === 'choice') {
      d.classList.add(f.options.length > 2 ? 'wide' : 'half');
      d.innerHTML = `<label><span>${f.label}</span></label><div class="seg" id="${id}s">` +
        f.options.map(o => `<button type="button" class="pill" data-v="${o.value}">${o.label}</button>`).join('') +
        `</div><input type="hidden" id="${id}" value="${f.sample}"><small>${f.hint}</small>`;
      box.appendChild(d);
      const hid = d.querySelector('input'), pills = d.querySelectorAll('.pill');
      const sync = () => pills.forEach(p => p.classList.toggle('on', p.dataset.v === String(hid.value)));
      pills.forEach(p => p.onclick = () => { hid.value = p.dataset.v; sync(); });
      hid.addEventListener('input', sync); sync(); els[i] = hid;
    } else {
      d.innerHTML = `<label for="${id}"><span>${f.label}</span></label>` +
        `<div class="inp ${f.kind === 'money' && f.key === 'Limit' ? 'm' : ''}">${f.kind === 'money' && f.key === 'Limit' ? `<em>${CFG.currency}</em>` : ''}` +
        `<input type="number" id="${id}" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.sample}" inputmode="decimal"></div><small>${f.hint}</small>`;
      box.appendChild(d); els[i] = d.querySelector('input');
    }
  });
  $('groups').appendChild(sec);
});

function setVals(obj) {
  CFG.features.forEach((f, i) => {
    if (obj[f.key] === undefined) return;
    els[i].value = obj[f.key]; els[i].dispatchEvent(new Event('input'));
  });
}
Object.keys(CFG.presets).forEach(name => {
  const b = document.createElement('button'); b.className = 'chip'; b.type = 'button'; b.textContent = name;
  b.onclick = () => setVals(CFG.presets[name]); $('presets').appendChild(b);
});
$('reset').onclick = () => {
  setVals(Object.fromEntries(CFG.features.map(f => [f.key, f.sample])));
  $('err').textContent = ''; $('amt').textContent = '—'; $('raw').textContent = '—'; $('m2').textContent = '—'; $('avail').textContent = '—'; $('ustat').textContent = 'balance ÷ limit'; $('bar').style.width = '0';
  last = 0; els.forEach(e => e.classList.remove('invalid'));
};

// ripple on buttons
document.addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  const r = b.getBoundingClientRect(), s = Math.max(r.width, r.height), el = document.createElement('span');
  el.className = 'rip'; el.style.cssText = `width:${s}px;height:${s}px;left:${e.clientX - r.left - s/2}px;top:${e.clientY - r.top - s/2}px`;
  b.appendChild(el); setTimeout(() => el.remove(), 600);
});

// 3D tilt on the card
const cc = $('cc'), scene = cc.parentElement;
scene.addEventListener('mousemove', e => {
  const r = scene.getBoundingClientRect(), x = (e.clientX - r.left) / r.width - .5, y = (e.clientY - r.top) / r.height - .5;
  cc.style.transform = `rotateY(${x * 14}deg) rotateX(${-y * 14}deg)`;
});
scene.addEventListener('mouseleave', () => cc.style.transform = '');

let last = 0;
function countUp(to) {
  const from = last, t0 = performance.now(), dur = 1200;
  (function tick(t) {
    const p = Math.min((t - t0) / dur, 1), e = 1 - Math.pow(1 - p, 3);
    $('amt').textContent = fmt(from + (to - from) * e); if (p < 1) requestAnimationFrame(tick);
  })(t0);
  last = to;
}

$('go').onclick = async () => {
  $('err').textContent = '';
  let ok = true;
  els.forEach((e, i) => { const f = CFG.features[i], v = e.value.trim() === '' ? NaN : Number(e.value);
    const bad = f.kind === 'choice' ? !f.options.some(o => o.value === v) : (!isFinite(v) || v < f.min || v > f.max); e.classList.toggle('invalid', bad); if (bad) ok = false; });
  if (!ok) { $('err').textContent = 'Please check the highlighted fields (valid numbers within range).'; return; }

  const go = $('go'); go.disabled = true; go.classList.add('loading'); $('gt').textContent = 'Predicting…';
  try {
    const values = els.map(e => Number(e.value));
    const r = await fetch('/predict', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({values})});
    const d = await r.json(); if (!r.ok) throw new Error(d.error || 'Prediction failed');
    await new Promise(res => setTimeout(res, 350));
    const shown = Math.max(d.prediction, 0);
    cc.classList.remove('pulse'); void cc.offsetWidth; cc.classList.add('pulse');
    countUp(shown);
    $('raw').textContent = d.prediction.toFixed(4);
    const lim = values[CFG.features.findIndex(f => f.key === 'Limit')] || 0;
    const u = lim > 0 ? shown / lim : 0;
    $('m2').textContent = (u * 100).toFixed(1) + '%';
    $('bar').style.width = Math.min(u, 1) * 100 + '%';
    $('ustat').textContent = u < 0.3 ? 'healthy' : u < 0.6 ? 'moderate' : 'high';
    $('avail').textContent = fmt(Math.max(lim - shown, 0));
    const li = document.createElement('li');
    li.innerHTML = `<span>${new Date().toLocaleTimeString()}</span><b>${fmt(shown)}</b>`; $('hist').prepend(li);
    while ($('hist').children.length > 5) $('hist').lastChild.remove();
  } catch (e) { $('err').textContent = e.message; }
  finally { go.disabled = false; go.classList.remove('loading'); $('gt').textContent = 'Predict'; }
};
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)

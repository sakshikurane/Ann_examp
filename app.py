import os
import pickle
import numpy as np
from flask import Flask, request
from jinja2 import Template

app = Flask(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "dl_examp")


def load_model(path: str):
    """Load the pickled Keras Sequential model if available."""
    if not os.path.exists(path):
        return None, f"Pickle file '{path}' not found — running with fallback scorer."
    try:
        with open(path, "rb") as f:
            model = pickle.load(f)
        return model, f"Model loaded successfully from '{path}'."
    except Exception as exc:
        return None, f"Could not load '{path}' ({exc}) — running with fallback scorer."


MODEL, MODEL_STATUS = load_model(MODEL_PATH)


def extract_features(review_text: str) -> np.ndarray:
    """Map review text into a (1, 10) float32 array matching input shape (None, 10)."""
    text = review_text.strip()
    words = text.split()
    word_count = len(words)
    char_count = len(text)
    avg_len = (char_count / word_count) if word_count else 0.0

    pos_lexicon = {
        "good", "great", "awesome", "amazing", "love", "loved", "excellent",
        "fantastic", "best", "nice", "happy", "helpful", "smooth", "perfect"
    }
    neg_lexicon = {
        "bad", "worst", "terrible", "awful", "hate", "hated", "poor",
        "slow", "buggy", "broken", "waste", "disappointed", "horrible", "fail"
    }

    tokens = [w.lower().strip(".,!?\"'()[]{}") for w in words]
    pos_hits = sum(1 for t in tokens if t in pos_lexicon)
    neg_hits = sum(1 for t in tokens if t in neg_lexicon)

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
    """Return sentiment label, normalized score (0-1), raw model output, and style tag."""
    features = extract_features(review_text)

    if MODEL is not None:
        raw_pred = MODEL.predict(features, verbose=0)
        raw_val = float(np.squeeze(raw_pred))
    else:
        raw_val = float((features[0][3] - features[0][4]) * 2.0 + features[0][5])

    score = float(1.0 / (1.0 + np.exp(-raw_val)))
    score = round(max(0.0, min(1.0, score)), 4)

    if score >= 0.60:
        return "Positive", score, round(raw_val, 4), "pos"
    if score <= 0.40:
        return "Negative", score, round(raw_val, 4), "neg"
    return "Neutral", score, round(raw_val, 4), "neu"


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sentiment Score Studio</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: 'Plus Jakarta Sans', sans-serif;
      min-height: 100vh;
      padding: 36px 16px;
      display: flex;
      align-items: center;
      justify-content: center;
      background: linear-gradient(130deg, #ff5f6d, #ffc371, #6a11cb, #2575fc);
      background-size: 260% 260%;
      animation: gradientFlow 14s ease infinite;
      color: #1e1b4b;
    }

    @keyframes gradientFlow {
      0% { background-position: 0% 50%; }
      50% { background-position: 100% 50%; }
      100% { background-position: 0% 50%; }
    }

    .card {
      width: 100%;
      max-width: 760px;
      background: rgba(255, 255, 255, 0.96);
      border-radius: 24px;
      padding: 36px;
      box-shadow: 0 28px 60px -15px rgba(15, 23, 42, 0.38);
    }

    .header { text-align: center; margin-bottom: 26px; }

    .pill {
      display: inline-block;
      padding: 6px 14px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      color: #5b21b6;
      background: #ede9fe;
      margin-bottom: 10px;
    }

    h1 {
      font-family: 'Outfit', sans-serif;
      font-size: 2.2rem;
      font-weight: 800;
      background: linear-gradient(90deg, #5b21b6, #e11d48, #0284c7);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 8px;
    }

    .subtitle { color: #475569; font-size: 0.98rem; }

    form { display: flex; flex-direction: column; gap: 14px; }

    label {
      font-family: 'Outfit', sans-serif;
      font-weight: 700;
      font-size: 1rem;
    }

    textarea {
      width: 100%;
      min-height: 125px;
      padding: 15px;
      border-radius: 16px;
      border: 2px solid #e2e8f0;
      font-family: 'Plus Jakarta Sans', sans-serif;
      font-size: 1rem;
      resize: vertical;
      box-shadow: inset 0 2px 5px rgba(15, 23, 42, 0.04);
    }

    textarea:focus {
      outline: none;
      border-color: #7c3aed;
      box-shadow: 0 0 0 4px rgba(124, 58, 237, 0.14);
    }

    button {
      align-self: flex-start;
      padding: 13px 26px;
      border: none;
      border-radius: 14px;
      font-family: 'Outfit', sans-serif;
      font-weight: 700;
      font-size: 1rem;
      color: #fff;
      background: linear-gradient(135deg, #7c3aed, #e11d48);
      box-shadow: 0 12px 24px -6px rgba(124, 58, 237, 0.45);
      cursor: pointer;
      transition: transform 0.18s ease;
    }

    button:hover { transform: translateY(-2px); }

    .panel {
      margin-top: 26px;
      padding: 22px;
      border-radius: 20px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      box-shadow: 0 12px 26px -8px rgba(15, 23, 42, 0.12);
    }

    .panel-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 16px;
      font-family: 'Outfit', sans-serif;
      font-weight: 700;
      font-size: 1.1rem;
    }

    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 14px;
      margin-bottom: 16px;
    }

    .box {
      background: #fff;
      border-radius: 16px;
      padding: 16px;
      box-shadow: 0 8px 18px -6px rgba(15, 23, 42, 0.08);
    }

    .box-title {
      font-size: 0.78rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #64748b;
      margin-bottom: 8px;
    }

    .box-val {
      font-family: 'Outfit', sans-serif;
      font-size: 1.6rem;
      font-weight: 800;
    }

    .tag {
      display: inline-block;
      padding: 6px 14px;
      border-radius: 999px;
      font-family: 'Outfit', sans-serif;
      font-weight: 700;
      font-size: 1.05rem;
    }

    .tag.pos { background: #dcfce7; color: #15803d; }
    .tag.neg { background: #fee2e2; color: #b91c1c; }
    .tag.neu { background: #fef3c7; color: #b45309; }

    .bar-bg {
      width: 100%;
      height: 11px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
      margin-top: 8px;
    }

    .bar-fill {
      height: 100%;
      background: linear-gradient(90deg, #ef4444, #f59e0b, #10b981);
    }

    .quote {
      background: #fff;
      border-left: 4px solid #7c3aed;
      padding: 12px 15px;
      border-radius: 10px;
      font-size: 0.94rem;
      color: #334155;
    }

    .foot {
      margin-top: 20px;
      text-align: center;
      font-size: 0.8rem;
      color: #64748b;
    }
  </style>
</head>
<body>
  <div class="card">
    <div class="header">
      <div class="pill">Flask + Keras ANN</div>
      <h1>Sentiment Score Studio</h1>
      <p class="subtitle">Type a review below to see the predicted sentiment and score.</p>
    </div>

    <form method="POST" action="/">
      <label for="review">Enter Review</label>
      <textarea id="review" name="review" placeholder="e.g., Fast delivery and super helpful support!" required>{{ review_text or "" }}</textarea>
      <button type="submit">Predict Sentiment</button>
    </form>

    {% if result %}
    <div class="panel">
      <div class="panel-top">
        <span>Sentiment &amp; Score Dashboard</span>
        <span style="font-size: 0.82rem; color: #6d28d9;">Raw Output: {{ result.raw_output }}</span>
      </div>

      <div class="grid">
        <div class="box">
          <div class="box-title">Sentiment</div>
          <span class="tag {{ result.tag }}">{{ result.sentiment }}</span>
        </div>

        <div class="box">
          <div class="box-title">Sentiment Score</div>
          <div class="box-val">{{ result.score }}</div>
          <div class="bar-bg">
            <div class="bar-fill" style="width: {{ (result.score * 100) | round(1) }}%;"></div>
          </div>
        </div>

        <div class="box">
          <div class="box-title">Score (%)</div>
          <div class="box-val">{{ (result.score * 100) | round(1) }}%</div>
        </div>
      </div>

      <div class="quote"><strong>Review:</strong> "{{ result.review }}"</div>
    </div>
    {% endif %}

    <div class="foot">{{ status_msg }}</div>
  </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    review_text = ""

    if request.method == "POST":
        review_text = request.form.get("review", "").strip()
        if review_text:
            sentiment, score, raw_val, tag = run_prediction(review_text)
            result = {
                "review": review_text,
                "sentiment": sentiment,
                "score": score,
                "raw_output": raw_val,
                "tag": tag,
            }

    return Template(HTML_PAGE).render(
        review_text=review_text,
        result=result,
        status_msg=MODEL_STATUS,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)

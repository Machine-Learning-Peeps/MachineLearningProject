from flask import Flask, render_template, request, jsonify
import pickle
import os
import re

import numpy as np

app = Flask(__name__)

# ─── Load Model ───────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')
MODEL_PATHS = [
    os.path.join(MODEL_DIR, 'model.pkl'),
    os.path.join(MODEL_DIR, 'filipino-word-sentiment-dictionary.pkl'),
]
VECTORIZER_PATH = os.path.join(MODEL_DIR, 'vectorizer.pkl')

model = None
vectorizer = None

try:
    loaded = None
    for path in MODEL_PATHS:
        if os.path.exists(path):
            with open(path, 'rb') as f:
                loaded = pickle.load(f)
            print(f"Loaded model artifact from {os.path.basename(path)}")
            break

    if loaded is None:
        raise FileNotFoundError(f"No model pickle found in {MODEL_DIR}")

    # If the pickle stores both model and vectorizer, use both.
    if isinstance(loaded, dict):
        model = loaded.get('model')
        vectorizer = loaded.get('vectorizer')
    else:
        model = loaded

    # Try loading separate vectorizer if exists
    if vectorizer is None and os.path.exists(VECTORIZER_PATH):
        with open(VECTORIZER_PATH, 'rb') as f:
            vectorizer = pickle.load(f)

    print("Model loaded successfully.")
except Exception as e:
    print(f"Could not load model: {e}")
    print("Running in DEMO mode with mock predictions.")


# ─── Prediction Logic ──────────────────────────────────────────────────────────
# Canonical order for 3-class probability lines (UI + demo)
SENT_CLASS_ORDER = ("negative", "neutral", "positive")

SENTIMENT_META = {
    'positive': {
        'label': 'Positive',
        'emoji': '＋',
        'color': 'positive',
        'description': 'The text leans positive—words and patterns match upbeat or favorable tone.',
    },
    'negative': {
        'label': 'Negative',
        'emoji': '－',
        'color': 'negative',
        'description': 'The text leans negative—words and patterns match critical or downbeat tone.',
    },
    'neutral': {
        'label': 'Neutral',
        'emoji': '•',
        'color': 'neutral',
        'description': 'The text is mostly neutral—factual, balanced, or without strong positive/negative markers.',
    },
}

def preprocess(text):
    text = text.lower().strip()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text


# Filipino / Tagalog + Cebuano cue words (for explanations when model is demo or non-linear)
POS_HINTS = {
    'salamat', 'maraming', 'thanks', 'ty', 'love', 'mahal', 'ganda', 'gwapo', 'gwapa', 'gwapo', 'cute',
    'saya', 'masaya', 'maligaya', 'tuwa', 'good', 'nice', 'great', 'mabait', 'magaling', 'galing',
    'sulit', 'the best', 'amazing', 'grateful', 'blessed', 'happy', 'enjoy', 'recommend', 'labyu',
    'labyu', 'heart', 'like', 'bet', 'bet ko', 'bet ka', 'keri', 'sana all', 'slay', 'ganda ganda',
    'sarap', 'sabog', 'solid', 'astig', 'angas', 'swerte', 'lami', 'nindot', 'kaayo', 'lami kaayo',
    'dako', 'tarong', 'buotan', 'maayo', 'maayo', 'kuyaw', 'happy kaayo', 'maka',
}
NEG_HINTS = {
    'hindi', 'di', "di", "hindi", 'dili', "dili", 'wala', 'walang', "walay", 'dapat',
    'ayaw', "ayaw", 'bad', 'bastos', 'bobo', 'tanga', 'gago', 'pangit', 'panget', 'hate',
    'galit', 'inis', 'boring', 'scam', 'fraud', 'joke', 'disappointed', 'sad', 'hassle', 'hassle',
    'kairita', 'nakakabwisit', 'bwisit', 'nakakalungkot', 'sakit', 'problema', 'mali', 'hindi ako',
    'lugi', 'bulok', 'panget', 'angry', 'frustrat', 'bug', 'hate ko', "ayoko", 'ayokong',
    'maldita', "bitter", "daot", "laos", "layo", "kuyaw",
}
NEU_HINTS = {
    'baka', 'siguro', 'maybe', "perhaps", "medyo", "parang", "hindi naman", "hindi masyado",
    "i think", "not sure", "basta", "ganun", "ganito", "lang", "just", "only",
    "naka", "ito", "yan", "meron", "wala naman",
}


def _tokenize_flexible(text: str) -> list[str]:
    text = re.sub(r"[^\w\s'ñÑ-]", " ", (text or "").lower(), flags=re.IGNORECASE)
    return [t for t in text.split() if t]


def _resolve_explain_target(m, vect) -> tuple:
    """(transform step(s), final estimator) for feature explanations."""
    if vect is not None:
        return vect, m
    try:
        from sklearn.pipeline import Pipeline

        if isinstance(m, Pipeline) and len(m.steps) >= 1:
            if len(m.steps) == 1:
                return None, m.steps[0][1]
            return m[:-1], m[-1]
    except Exception:
        pass
    return None, m


def _class_row_index(m, target_sent: str) -> int:
    classes = _model_classes(m)
    if not classes:
        return 0
    for i, c in enumerate(classes):
        if normalize_sentiment_label(c) == target_sent:
            return i
    return 0


def _top_feature_contrib_linear(vect, m, cleaned: str, sentiment: str, k: int = 6) -> list[tuple[str, float]]:
    if vect is None or not hasattr(m, "coef_") or not cleaned.strip():
        return []
    try:
        X = vect.transform([cleaned])
        ravel = X.toarray().ravel() if hasattr(X, "toarray") else None
    except Exception:
        return []
    if ravel is None or ravel.max() == 0:
        return []
    row = _class_row_index(m, sentiment)
    coef = np.asarray(m.coef_, dtype=np.float64)
    w = coef[row] if coef.ndim > 1 else coef
    w = w.ravel()
    if w.shape[0] != ravel.shape[0]:
        return []
    contribs = ravel * w
    try:
        names = np.asarray(vect.get_feature_names_out(), dtype=object)
    except Exception:
        return []
    out: list[tuple[str, float]] = []
    for j in np.argsort(contribs)[::-1]:
        if ravel[j] > 0 and contribs[j] > 0:
            out.append((str(names[j]), float(contribs[j])))
        if len(out) >= k:
            break
    return out


def _top_feature_nb(vect, m, cleaned: str, sentiment: str, k: int = 6) -> list[str]:
    if vect is None or not hasattr(m, "feature_log_prob_") or not cleaned.strip():
        return []
    try:
        X = vect.transform([cleaned])
    except Exception:
        return []
    ravel = X.toarray().ravel() if hasattr(X, "toarray") else np.asarray(X).ravel()
    idxs = np.where(ravel > 0)[0]
    if idxs.size == 0:
        return []
    row = _class_row_index(m, sentiment)
    logp = m.feature_log_prob_[row]
    best = logp[idxs]
    order = np.argsort(-best)[:k]
    try:
        names = vect.get_feature_names_out()
    except Exception:
        return []
    return [str(names[idxs[i]]) for i in order]


def _keyword_hits_for_sentiment(text: str, sentiment: str) -> tuple[list[str], list[str]]:
    """Heuristic alignment of matched cue words to predicted class."""
    toks = set(_tokenize_flexible(text))
    pos_hit = sorted(toks & POS_HINTS)
    neg_hit = sorted(toks & NEG_HINTS)
    ne_hit = [t for t in sorted(toks) if t in NEU_HINTS and t not in pos_hit and t not in neg_hit][:4]

    if sentiment == "positive":
        return [w for w in pos_hit if w], []
    if sentiment == "negative":
        return [w for w in neg_hit if w], []
    return [t for t in (ne_hit + pos_hit[:1] + neg_hit[:1]) if t], []


def _model_classes(m) -> list | None:
    if m is None:
        return None
    if hasattr(m, "classes_"):
        return list(m.classes_)
    try:
        if hasattr(m, "named_steps") and m.named_steps and hasattr(m[-1], "classes_"):
            return list(m[-1].classes_)
    except Exception:
        pass
    return None


def _proba_breakdown(m, proba) -> str | None:
    classes = _model_classes(m)
    if proba is None or classes is None:
        return None
    parts: list[str] = []
    pairs = list(zip(proba, classes))
    pairs.sort(key=lambda t: -float(t[0]))
    for p, c in pairs:
        key = normalize_sentiment_label(c)
        label = SENTIMENT_META.get(key, SENTIMENT_META["neutral"])
        name = label["label"]
        pct = int(round(float(p) * 100))
        parts.append(f"{name} {pct}%")
    return " · ".join(parts)


def _line_from_decision_scores(m, s: np.ndarray) -> str | None:
    """For models without Platt: map decision scores to a human-readable one-line view."""
    s = np.asarray(s, dtype=np.float64).ravel()
    if s.size == 0:
        return None
    classes = _model_classes(m)
    if not classes:
        return None
    n = len(classes)
    if s.size == 1 and n == 2:
        t = float(np.clip(s[0], -30.0, 30.0))
        p1 = 1.0 / (1.0 + float(np.exp(-t)))
        p0 = 1.0 - p1
        k0 = normalize_sentiment_label(classes[0])
        k1 = normalize_sentiment_label(classes[1])
        n0 = SENTIMENT_META.get(k0, SENTIMENT_META["neutral"])["label"]
        n1 = SENTIMENT_META.get(k1, SENTIMENT_META["neutral"])["label"]
        return f"{n0} {int(round(p0 * 100))}% · {n1} {int(round(p1 * 100))}%"
    if s.size == n and n >= 2:
        e = np.exp(s - s.max())
        p = e / (e.sum() + 1e-12)
        by_key: dict[str, float] = {}
        for i, c in enumerate(classes):
            by_key[normalize_sentiment_label(c)] = float(p[i])
        if n == 3:
            return " · ".join(
                f"{SENTIMENT_META[k]['label']} {int(round(by_key.get(k, 0.0) * 100))}%"
                for k in SENT_CLASS_ORDER
            )
        parts = [
            f"{SENTIMENT_META.get(normalize_sentiment_label(c), SENTIMENT_META['neutral'])['label']}"
            f" {int(round(p[i] * 100))}%"
            for i, c in enumerate(classes)
        ]
        return " · ".join(parts)
    return None


def build_explanations(
    text: str,
    cleaned: str,
    sentiment: str,
    confidence: float,
    is_demo: bool,
    m,
    vect,
    proba_line: str | None = None,
) -> dict:
    """
    Return human-facing reasons. Uses model structure when possible, else heuristics.
    proba_line: pre-formatted "Label X% · …" from the predictor (demo or sklearn).
    """
    points: list[str] = []
    lead = SENTIMENT_META.get(sentiment, SENTIMENT_META["neutral"])["description"]
    c = float(confidence) if confidence is not None else 0.0
    if c > 1.0:  # decision_function or odd scale
        c = min(1.0, c / 100.0) if c <= 100 else 0.75

    if proba_line:
        label = "Demo-style class mix" if is_demo else "Model class scores"
        points.append(f"{label}: {proba_line}.")

    toks: list[str] = []
    if m is not None and not is_demo:
        v_eff, m_eff = _resolve_explain_target(m, vect)
        linear = _top_feature_contrib_linear(v_eff, m_eff, cleaned, sentiment, k=5) if v_eff is not None else []
        toks = [a for a, _ in linear] if linear else (
            _top_feature_nb(v_eff, m_eff, cleaned, sentiment, k=5) if v_eff is not None else []
        )
        if toks:
            label = SENTIMENT_META[sentiment]["label"].lower()
            wlist = "”, “".join(toks[:5])
            points.append(
                f"Words the model used most for “{label}” in this line: “{wlist}”."
            )

    kws, _ = _keyword_hits_for_sentiment(text, sentiment)
    if kws:
        points.append("Extra cues in your text: " + ", ".join(kws[:6]) + ".")

    if is_demo and not toks and not kws:
        points.append(
            "Running in demo mode: add model.pkl in /model/ for feature weights from your trained model."
        )

    # Only when we do not already show per-class scores (e.g. raw decision_function)
    if not proba_line and c < 0.4 and 0 < c <= 1:
        points.append(
            "The model score is on the low side—your line may be mixed, sarcastic, or very short."
        )
    elif not proba_line and 0.4 <= c < 0.6:
        points.append("Confidence is moderate; another class could be close behind.")

    if not points:
        points.append(lead)
    return {"summary": lead, "points": points[:5]}


def normalize_sentiment_label(prediction):
    if isinstance(prediction, (int, float)):
        return 'positive' if int(prediction) == 1 else 'negative'

    sentiment = str(prediction).strip().lower()

    if sentiment in SENTIMENT_META:
        return sentiment

    if sentiment in {'1', 'pos', 'positive', 'positive sentiment'}:
        return 'positive'
    if sentiment in {'0', 'neg', 'negative', 'negative sentiment'}:
        return 'negative'

    if 'pos' in sentiment:
        return 'positive'
    if 'neg' in sentiment:
        return 'negative'

    return 'neutral'

def _demo_proba_string(p_neg: float, p_neu: float, p_pos: float) -> str:
    t = p_neg + p_neu + p_pos
    if t <= 0:
        return "Negative 0% · Neutral 0% · Positive 0%"
    a, b, c = p_neg / t, p_neu / t, p_pos / t
    return " · ".join(
        f"{SENTIMENT_META[k]['label']} {int(round(p * 100))}%"
        for k, p in zip(SENT_CLASS_ORDER, (a, b, c))
    )


def mock_predict(text_lower: str):
    """Fallback demo: keyword tilt + 3-way pseudo-probabilities (negative, neutral, positive)."""
    positive_words = [
        "mahal", "love", "ganda", "ayos", "masaya", "salamat",
        "good", "great", "nice", "happy", "beautiful", "lami",
        "nindot", "maganda", "saya", "pogi",
    ]
    negative_words = [
        "ayaw", "bad", "pangit", "hate", "galit", "malain",
        "grabe", "dili", "hindi", "wala", "walay", "pait",
    ]
    pos = sum(1 for w in positive_words if w in text_lower)
    neg = sum(1 for w in negative_words if w in text_lower)
    if pos > neg:
        p_pos = 0.5 + min(0.4, 0.12 * (pos - neg))
        p_neg = max(0.05, 0.18 - 0.03 * (pos - neg))
        p_neu = 1.0 - p_pos - p_neg
        s = "positive"
    elif neg > pos:
        p_neg = 0.5 + min(0.4, 0.12 * (neg - pos))
        p_pos = max(0.05, 0.18 - 0.03 * (neg - pos))
        p_neu = 1.0 - p_neg - p_pos
        s = "negative"
    else:
        p_neu = 0.48
        p_pos = 0.26
        p_neg = 0.26
        s = "neutral"
    t = p_neg + p_neu + p_pos
    p_neg, p_neu, p_pos = p_neg / t, p_neu / t, p_pos / t
    conf = max(p_neg, p_neu, p_pos)
    return s, round(float(conf), 2), (p_neg, p_neu, p_pos)


def predict_sentiment(text: str) -> tuple:
    cleaned = preprocess(text)
    is_demo = False
    proba_line = None

    if model is None:
        is_demo = True
        sentiment, confidence, p3 = mock_predict(cleaned)
        p_neg, p_neu, p_pos = p3
        proba_line = _demo_proba_string(p_neg, p_neu, p_pos)
        return sentiment, confidence, is_demo, cleaned, proba_line

    try:
        if vectorizer:
            features = vectorizer.transform([cleaned])
        else:
            features = [text]

        prediction = model.predict(features)[0]
        sentiment = normalize_sentiment_label(prediction)

        confidence = 0.85
        proba_line = None
        proba = None
        try:
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(features)[0]
                confidence = round(float(max(proba)), 2)
                proba_line = _proba_breakdown(model, proba)
        except (AttributeError, NotImplementedError, ValueError):
            pass

        if proba is None and hasattr(model, "decision_function"):
            dec = np.asarray(model.decision_function(features), dtype=np.float64)
            s = dec.ravel()
            if s.size:
                proba_line = proba_line or _line_from_decision_scores(model, s)
                if s.size == 1:
                    t = float(np.clip(s[0], -30.0, 30.0))
                    p1 = 1.0 / (1.0 + float(np.exp(-t)))
                    confidence = max(p1, 1.0 - p1)
                else:
                    e2 = np.exp(s - s.max())
                    p2 = e2 / (e2.sum() + 1e-12)
                    confidence = float(max(p2))
        return sentiment, confidence, is_demo, cleaned, proba_line

    except Exception as e:
        print(f"Prediction error: {e}")
        is_demo = True
        sentiment, confidence, p3 = mock_predict(cleaned)
        p_neg, p_neu, p_pos = p3
        proba_line = _demo_proba_string(p_neg, p_neu, p_pos)
        return sentiment, confidence, is_demo, cleaned, proba_line


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '').strip()

    if not text:
        return jsonify({'error': 'Please enter some text.'}), 400
    if len(text) > 1000:
        return jsonify({'error': 'Text is too long. Max 1000 characters.'}), 400

    sentiment, confidence, is_demo, cleaned, proba_line = predict_sentiment(text)
    meta = SENTIMENT_META.get(sentiment, SENTIMENT_META['neutral'])
    conf = float(confidence) if confidence is not None else 0.0
    if conf <= 1.0:
        confidence_pct = int(round(conf * 100))
    else:
        confidence_pct = int(min(max(conf, 0), 100))

    exp = build_explanations(
        text,
        cleaned,
        sentiment,
        conf,
        is_demo,
        model,
        vectorizer,
        proba_line=proba_line,
    )

    return jsonify({
        'sentiment': sentiment,
        'label': meta['label'],
        'emoji': meta['emoji'],
        'color': meta['color'],
        'description': exp['summary'],
        'reasons': exp['points'],
        'confidence': confidence_pct,
        'demo_mode': is_demo,
        'word_count': len(text.split()),
        'char_count': len(text),
    })


if __name__ == '__main__':
    app.run(debug=True)

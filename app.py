"""Web interface for the entity-level Twitter sentiment models and the manipulation detector.

Start:  streamlit run app.py
Needs:  preprocessing.py and the folder saved_models/ produced by NLPcoursework_BERTweet.ipynb
        (sections 6.5, 8.3 and 8.6). Another location can be set with the env variable SAVED_MODELS_DIR
        or in the sidebar.
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.sparse import csr_matrix, hstack

from manipulation import (DEFAULT_MODEL_NAME, EMOTIONS, MANIPULATIVE, NLI_MODEL, NOT_MANIPULATIVE, PROPAGANDA_MODEL,
                          ThresholdConfig, ThresholdDecisionLayer, rule_signals, threshold_label)
import manipulation as manipulation_module
from preprocessing import Preprocessor, TweetPreprocessor, ensure_nltk_resources, entity_to_text, prepare_tweet

st.set_page_config(page_title="Entity Sentiment · BERTweet vs TF-IDF", page_icon="💬", layout="wide")

BERT_NAME = "BERTweet fine-tuned"
LABEL_COLORS = {"Negative": "#d64545", "Neutral": "#8a8f98", "Positive": "#2e9e5b", "Irrelevant": "#c9a227"}
DEFAULT_DIR = Path(os.environ.get("SAVED_MODELS_DIR", Path(__file__).resolve().parent / "saved_models"))

EXAMPLES = {
    "— custom text —": ("", ""),
    "iPhone vs Samsung (Samsung)": ("I like Iphone becauce Samsung can not make any good phones!", "Samsung"),
    "iPhone vs Samsung (Iphone)": ("I like Iphone becauce Samsung can not make any good phones!", "Iphone"),
    "Warzone update": ("The new Warzone update completely broke the servers, unplayable trash!", "CallOfDuty"),
    "Coffee (not about the entity)": ("Just had a great cup of coffee this morning", "CallOfDuty"),
    "Borderlands love": ("Just finished Borderlands 3 with friends, honestly one of the best co-op games ever 😍", "Borderlands"),
    "Sarcasm": ("Wow, thanks @EAMaddenNFL for yet another game that crashes every 10 minutes. Great job.", "MaddenNFL"),
}

MANIP_EXAMPLES = {
    "Manipulative: name calling + urgency": "Only an IDIOT would still buy their games. Everyone is leaving, wake up before it's too late!",
    "Manipulative: boycott + conspiracy": "Boycott EA now! They don't want you to know how much they rip people off with loot boxes. Share this!",
    "Manipulative: scare tactics": "Xbox is DYING and Microsoft is hiding it. Sell your console now before it's too late!",
    "Angry complaint (not manipulative)": "The new Warzone update broke the servers again, really annoying tonight.",
    "Worry (not manipulative)": "I am honestly worried my Verizon bill will go up again next month.",
    "Neutral tweet": "Watching the Dota 2 tournament stream, the final is tomorrow at 6pm.",
    "Short text": "lol nice",
    "— custom text —": "",
}
EMOTION_COLORS = {"anger": "#d64545", "disgust": "#8e5aa8", "fear": "#e08a3c", "joy": "#2e9e5b",
                  "neutral": "#8a8f98", "sadness": "#4a78c2", "surprise": "#c9a227"}
CUE_COLORS = {"name_calling": "#f4a6a6", "loaded_language": "#f7c59f", "fear_urgency": "#f9e79f",
              "bandwagon": "#a9dfbf", "black_and_white": "#aed6f1", "call_to_action": "#d7bde2",
              "conspiracy": "#f5b7b1", "shouting": "#d5dbdb", "exclamations": "#d5dbdb"}


# ----------------------------------------------------------------------------------------------
# Loading (cached: models are read from disk only once per process)
# ----------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading TF-IDF models…")
def load_tfidf(directory: str):
    import joblib
    import sklearn

    directory = Path(directory) / "tfidf"
    if not (directory / "meta.json").exists():
        return None
    ensure_nltk_resources()
    meta = json.loads((directory / "meta.json").read_text())
    return {
        "meta": meta,
        "sklearn_mismatch": meta.get("sklearn_version") not in (None, sklearn.__version__),
        "variants": {
            "baseline": {
                "vectorizer": joblib.load(directory / "baseline_vectorizer.joblib"),
                "models": joblib.load(directory / "baseline_models.joblib"),
                "entity_columns": meta["baseline_entity_columns"],
                "preprocessor": Preprocessor(),
            },
            "entity": {
                "vectorizer": joblib.load(directory / "entity_vectorizer.joblib"),
                "models": joblib.load(directory / "entity_models.joblib"),
                "entity_columns": meta["entity_entity_columns"],
                "preprocessor": TweetPreprocessor(replace_entity=True, lemmatize=True,
                                                  entity_names=meta["known_entities"]),
            },
        },
    }


@st.cache_resource(show_spinner="Loading BERTweet (≈540 MB)…")
def load_bert(directory: str, force_cpu: bool = False):
    directory = Path(directory) / "bertweet_entity_sentiment"
    if not (directory / "config.json").exists():
        return None, "folder `bertweet_entity_sentiment` not found"
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as err:
        return None, f"torch / transformers are not installed ({err})"

    if force_cpu:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    import transformers

    tokenizer = AutoTokenizer.from_pretrained(directory, normalization=True, use_fast=False)
    # output_loading_info: lists weights that were missing in the checkpoint (and therefore randomly initialised)
    model, loading_info = AutoModelForSequenceClassification.from_pretrained(directory, output_loading_info=True)
    model = model.to(device).eval()
    saved_config = json.loads((directory / "config.json").read_text())
    history_path = directory / "training_history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else None
    import importlib.util

    has_emoji = importlib.util.find_spec("emoji") is not None  # BERTweet normalisation turns emoji into text with it
    env = {"transformers": transformers.__version__, "torch": torch.__version__,
           "tokenizer": type(tokenizer).__name__, "emoji": has_emoji}
    trained_env = dict((history or {}).get("versions") or {})
    if "transformers" not in trained_env and saved_config.get("transformers_version"):
        trained_env["transformers"] = saved_config["transformers_version"]  # written by save_pretrained
    loading_problems = {k: list(v) for k, v in loading_info.items() if k != "error_msgs" and v}
    tokenizer_files = sorted(p.name for p in directory.iterdir() if "token" in p.name or p.suffix in (".txt", ".codes"))
    return {"tokenizer": tokenizer, "model": model, "device": device, "torch": torch, "history": history,
            "env": env, "trained_env": trained_env, "loading_problems": loading_problems,
            "tokenizer_files": tokenizer_files}, None


@st.cache_data(show_spinner="BERTweet self-check on test tweets…")
def bert_self_check(_bert, _test_pred, key: str, n: int = 64):
    """Re-predict n test tweets and compare with the predictions saved by the notebook (section 8.6).

    If the model here gets the same input as in the notebook, the predictions must coincide.
    """
    if _test_pred is None or "pred :: BERTweet fine-tuned" not in _test_pred:
        return None
    sample = _test_pred.sample(min(n, len(_test_pred)), random_state=0)
    res = predict_bert(_bert, sample["Tweet"].astype(str).tolist(), sample["Entity"].astype(str).tolist())
    saved = sample["pred :: BERTweet fine-tuned"].to_numpy()
    prob_cols = [f"prob_{lab} :: BERTweet fine-tuned" for lab in res["labels"]]
    max_prob_diff = (float(np.abs(sample[prob_cols].to_numpy() - res["scores"]).max())
                     if all(c in sample for c in prob_cols) else None)
    live = pd.Series(res["pred"]).value_counts(normalize=True).round(3).to_dict()
    return {"n": len(sample), "agree": float((res["pred"] == saved).mean()), "max_prob_diff": max_prob_diff,
            "live_distribution": live,
            "saved_distribution": pd.Series(saved).value_counts(normalize=True).round(3).to_dict()}


@st.cache_resource(show_spinner="Loading DistilRoBERTa (emotions) for manipulation detection…")
def load_manipulation(directory: str, allow_hub: bool):
    try:
        from manipulation import ManipulationDetector
    except ImportError as err:
        return None, f"torch / transformers are not installed ({err})", None
    local = Path(directory) / "manipulation"
    try:
        if (local / "decision_config.json").exists():
            det = ManipulationDetector.load(local)
            return det, None, json.loads((local / "decision_config.json").read_text())["thresholds"]
        if allow_hub:
            return ManipulationDetector(DEFAULT_MODEL_NAME), None, None
        return None, "folder `manipulation` not found", None
    except Exception as err:  # e.g. no internet for the hub download
        return None, f"loading error ({type(err).__name__}: {err})", None


BASELINES = {
    "propaganda": {"title": "IDA-SERICS PropagandaDetection", "model": PROPAGANDA_MODEL, "score": "P(PROPAGANDA)",
                   "note": "DistilBERT, ≈270 MB"},
    "nli": {"title": "BART-MNLI zero-shot (NLI)", "model": NLI_MODEL, "score": "P(manipulative)",
            "note": "≈1.6 GB, a few seconds per tweet on CPU"},
}


@st.cache_resource(show_spinner="Loading the comparison detector…")
def load_baseline(kind: str):
    try:
        import manipulation

        cls = manipulation.PropagandaBaseline if kind == "propaganda" else manipulation.NLIBaseline
        return cls(), None
    except Exception as err:
        return None, f"{type(err).__name__}: {err}"


@st.cache_data(show_spinner="Detector is computing probabilities…", max_entries=256)
def baseline_probs(_detector, texts: tuple, kind: str):
    return _detector.probs(list(texts))


@st.cache_data
def load_control_comparison(directory: str):
    base = Path(directory) / "manipulation"
    per_tweet, summary = base / "control_comparison.csv", base / "detector_comparison.csv"
    return (pd.read_csv(per_tweet) if per_tweet.exists() else None,
            pd.read_csv(summary, index_col=0) if summary.exists() else None)


@st.cache_data
def load_test_manipulation(directory: str):
    path = Path(directory) / "manipulation" / "test_manipulation.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner="DistilRoBERTa is detecting emotions…", max_entries=256)
def manip_emotions(_detector, texts: tuple, model_key: str):
    return _detector.emotion_probs(list(texts))


@st.cache_data(show_spinner="Applying rules…")
def manip_rule_signals(texts: tuple):
    return [rule_signals(t) for t in texts]


@st.cache_data
def load_metrics(directory: str):
    path = Path(directory) / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data
def load_test_predictions(directory: str):
    path = Path(directory) / "test_predictions.csv"
    return pd.read_csv(path) if path.exists() else None


# ----------------------------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------------------------
def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def tfidf_model_index(tfidf):
    """Display name -> (variant, model name inside the saved dict)."""
    index = {}
    for variant, part in tfidf["variants"].items():
        suffix = "baseline" if variant == "baseline" else "entity-aware"
        for name in part["models"]:
            index[f"{name} · TF-IDF {suffix}"] = (variant, name)
    return index


def predict_tfidf(tfidf, variant, model_name, tweets, entities):
    part = tfidf["variants"][variant]
    lookup = {e.lower(): e for e in part["entity_columns"]}
    canon = [lookup.get(str(e).lower().strip(), str(e).strip()) for e in entities]
    pre = part["preprocessor"]
    if variant == "baseline":
        tokens = [pre.clean_text(t) for t in tweets]
    else:
        tokens = [pre.clean_text(t, e) for t, e in zip(tweets, canon)]

    text_matrix = part["vectorizer"].transform([" ".join(tok) for tok in tokens])
    entity_matrix = pd.get_dummies(pd.Series(canon)).reindex(columns=part["entity_columns"], fill_value=0)
    X = hstack([text_matrix, csr_matrix(entity_matrix.to_numpy(dtype=np.float32))]).tocsr()

    clf = part["models"][model_name]
    if hasattr(clf, "predict_proba"):
        scores, calibrated = clf.predict_proba(X), True
    else:  # LinearSVC: decision scores -> softmax, only for a relative picture
        scores, calibrated = softmax(clf.decision_function(X)), False
    return {
        "labels": list(clf.classes_),
        "scores": scores,
        "pred": clf.predict(X),
        "calibrated": calibrated,
        "tokens": tokens,
        "known": [c in part["entity_columns"] for c in canon],
    }


def predict_bert(bert, tweets, entities, batch_size=32, max_length=128):
    torch, tok, model = bert["torch"], bert["tokenizer"], bert["model"]
    all_probs = []
    with torch.no_grad():
        for start in range(0, len(tweets), batch_size):
            enc = tok(
                [entity_to_text(e) for e in entities[start:start + batch_size]],
                [prepare_tweet(t) for t in tweets[start:start + batch_size]],
                truncation="only_second", max_length=max_length, padding=True, return_tensors="pt",
            ).to(bert["device"])
            all_probs.append(torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy())
    probs = np.concatenate(all_probs)
    labels = [model.config.id2label[i] for i in range(probs.shape[1])]
    model_input = tok.decode(
        tok(entity_to_text(entities[0]), prepare_tweet(tweets[0]),
            truncation="only_second", max_length=max_length)["input_ids"]
    ) if tweets else ""
    return {"labels": labels, "scores": probs, "pred": np.array(labels)[probs.argmax(1)],
            "calibrated": True, "model_input": model_input}


def run_model(display_name, tweets, entities, tfidf, bert, index):
    if display_name == BERT_NAME:
        return predict_bert(bert, tweets, entities)
    variant, name = index[display_name]
    return predict_tfidf(tfidf, variant, name, tweets, entities)


# ----------------------------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------------------------
def prob_chart(labels, scores, calibrated):
    order = np.argsort(scores)
    fig = go.Figure(go.Bar(
        x=[scores[i] for i in order], y=[labels[i] for i in order], orientation="h",
        marker_color=[LABEL_COLORS.get(labels[i], "#4a78c2") for i in order],
        text=[f"{scores[i]:.1%}" for i in order], textposition="outside", cliponaxis=False,
    ))
    fig.update_layout(height=170, margin=dict(l=0, r=40, t=10, b=10),
                      xaxis=dict(range=[0, 1.05], tickformat=".0%", showgrid=False, visible=False),
                      showlegend=False)
    return fig


def confusion_chart(cm, labels, normalize):
    cm = np.asarray(cm, dtype=float)
    shown = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    text = [[f"{v:.2f}" if normalize else f"{int(v)}" for v in row] for row in shown]
    fig = go.Figure(go.Heatmap(z=shown, x=labels, y=labels, colorscale="Blues", text=text,
                               texttemplate="%{text}", showscale=False,
                               hovertemplate="True: %{y}<br>Predicted: %{x}<br>%{text}<extra></extra>"))
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis_title="Predicted class", yaxis_title="True class",
                      yaxis=dict(autorange="reversed"))
    return fig


def report_table(report, labels):
    rows = {lab: report[lab] for lab in labels if lab in report}
    for key in ("macro avg", "weighted avg"):
        if key in report:
            rows[key] = report[key]
    df = pd.DataFrame(rows).T[["precision", "recall", "f1-score", "support"]]
    df["support"] = df["support"].astype(int)
    return df


def manip_config():
    """ThresholdConfig from the sliders (session_state), defaults = thresholds saved with the detector."""
    base = ThresholdConfig(**manip_saved_thresholds) if manip_saved_thresholds else ThresholdConfig()
    for key, value in base.to_dict().items():
        st.session_state.setdefault(f"mt_{key}", value)
    return ThresholdConfig(**{k: st.session_state[f"mt_{k}"] for k in base.to_dict()})


def highlight(text, fired):
    import html as _html
    spans = []
    for f in fired:
        for phrase in f["matches"]:
            for m in re.finditer(re.escape(str(phrase)), text, flags=re.IGNORECASE):
                spans.append((m.start(), m.end(), f["cue"]))
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    out, pos = [], 0
    for start, end, cue in spans:
        if start < pos:
            continue
        out.append(_html.escape(text[pos:start]))
        out.append(f"<mark title='{cue}' style='background:{CUE_COLORS.get(cue, '#eee')};padding:1px 3px;"
                   f"border-radius:3px'>{_html.escape(text[start:end])}</mark>")
        pos = end
    out.append(_html.escape(text[pos:]))
    return "".join(out)


def emotion_chart(emotions):
    order = sorted(emotions, key=emotions.get)
    fig = go.Figure(go.Bar(x=[emotions[e] for e in order], y=order, orientation="h",
                           marker_color=[EMOTION_COLORS.get(e, "#999") for e in order],
                           text=[f"{emotions[e]:.0%}" for e in order], textposition="outside", cliponaxis=False))
    fig.update_layout(height=270, margin=dict(l=0, r=40, t=10, b=10), showlegend=False,
                      xaxis=dict(range=[0, 1.05], tickformat=".0%", showgrid=False))
    return fig


def threshold_chart(d, cfg):
    """Every emotion feature next to the threshold it is compared with; red = crosses into 'manipulative'."""
    e = d.emotions
    rows = [  # (name, value, threshold, crossing means manipulative?)
        ("neutral (R1, calm)", e["neutral"], cfg.neutral_max, False),
        ("fear (R2)", e["fear"], cfg.fear_threshold, True),
        ("anger + disgust (R3)", e["anger"] + e["disgust"], cfg.outrage_threshold, True),
        ("pressure ≥ high (R4)", d.pressure, cfg.pressure_high, True),
        ("pressure ≤ low (R5)", d.pressure, cfg.pressure_low, False),
        ("final score (R6)", d.score, cfg.combined_threshold, True),
    ]
    names = [r[0] for r in rows][::-1]
    values = [min(r[1], 1.0) for r in rows][::-1]
    colors = []
    for name, value, thr, manip_side in rows[::-1]:
        if "≤ low" in name:
            crossed = value <= thr
        else:
            crossed = value >= thr
        colors.append(("#c0392b" if manip_side else "#2e9e5b") if crossed else "#c8ccd2")
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker_color=colors,
                           text=[f"{v:.2f}" for v in values], textposition="outside", cliponaxis=False))
    for i, (name, value, thr, _) in enumerate(rows[::-1]):
        fig.add_shape(type="line", x0=thr, x1=thr, y0=i - 0.42, y1=i + 0.42, line=dict(color="#222", width=2))
    fig.update_layout(height=270, margin=dict(l=0, r=40, t=10, b=10), showlegend=False,
                      xaxis=dict(range=[0, 1.08], showgrid=False))
    return fig


def split_entities(text):
    return [e.strip() for e in str(text).split(",") if e.strip()]


def sync_text_from_pills(entity_key, pills_key):
    """Pills changed: selected training entities + any custom (unknown) entities already typed."""
    selected = st.session_state.get(pills_key) or []
    known_lower = {e.lower() for e in KNOWN_ENTITIES}
    custom = [e for e in split_entities(st.session_state.get(entity_key, "")) if e.lower() not in known_lower]
    st.session_state[entity_key] = ", ".join([*selected, *custom])


def sync_pills_from_text(entity_key, pills_key):
    """Text changed by hand: highlight the training entities that it names (case-insensitive)."""
    lookup = {e.lower(): e for e in KNOWN_ENTITIES}
    st.session_state[pills_key] = [lookup[e.lower()] for e in split_entities(st.session_state.get(entity_key, ""))
                                   if e.lower() in lookup]


# English texts for the decisions, built here from the decision's numbers, so the interface stays in English
# whatever language manipulation.py uses for its own reason / cue descriptions.
CUE_EN = {
    "name_calling": "Name calling / insults", "loaded_language": "Emotionally loaded language",
    "fear_urgency": "Fear and urgency", "bandwagon": "Bandwagon (appeal to the majority)",
    "black_and_white": "Black-and-white wording, absolutes", "call_to_action": "Call to action",
    "conspiracy": "Conspiracy framing", "shouting": "CAPS (shouting)", "exclamations": "Repeated !!! / ???",
}


def cue_en(cue):
    return CUE_EN.get(cue, cue)


def reason_en(d, cfg):
    e, r, p = d.emotions, d.rule_score, d.pressure
    cues = sorted({f["cue"] for f in d.fired})
    fear_cues = ", ".join(c for c in cues if c in manipulation_module.FEAR_CUES)
    outrage_cues = ", ".join(c for c in cues if c in manipulation_module.OUTRAGE_CUES)
    combined = cfg.alpha * p + (1 - cfg.alpha) * r
    return {
        "R0_short_but_strong_cues": f"Short text, but strong rhetorical cues (rule={r:.2f})",
        "R0_too_short": f"Text too short (fewer than {cfg.min_words} words)",
        "R1_calm": f"Calm text: neutral={e['neutral']:.2f} ≥ {cfg.neutral_max:.2f}, few cues (rule={r:.2f})",
        "R2_fear_appeal": f"Fear appeal: fear={e['fear']:.2f} ≥ {cfg.fear_threshold:.2f} + {fear_cues}",
        "R3_outrage_appeal": f"Outrage appeal: anger+disgust={e['anger'] + e['disgust']:.2f} ≥ "
                             f"{cfg.outrage_threshold:.2f} + {outrage_cues}",
        "R4_extreme_pressure": f"Extreme emotional pressure: pressure={p:.2f} ≥ {cfg.pressure_high:.2f}, "
                               f"rule={r:.2f} ≥ {cfg.pressure_high_rule_min:.2f}",
        "R5_low_pressure": f"Little pressure: pressure={p:.2f} ≤ {cfg.pressure_low:.2f} (dominant: {d.dominant_emotion})",
        "R6_gray_zone": f"Gray zone: {cfg.alpha:.2f}·pressure + {1 - cfg.alpha:.2f}·rule = {combined:.2f} "
                        f"{'≥' if d.label == MANIPULATIVE else '<'} {cfg.combined_threshold:.2f}",
    }.get(d.rule, d.reason)


# ----------------------------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------------------------
st.sidebar.title("💬 Entity Sentiment")
save_dir = st.sidebar.text_input("Saved models folder", str(DEFAULT_DIR))

tfidf = load_tfidf(save_dir)
force_cpu = st.sidebar.checkbox("BERTweet on CPU only", value=False,
                                help="Disables CUDA / Apple MPS. Turn it on if the self-check below fails.")
bert, bert_error = load_bert(save_dir, force_cpu)
metrics = load_metrics(save_dir)
test_pred = load_test_predictions(save_dir)
allow_hub = st.sidebar.checkbox("Download DistilRoBERTa from Hugging Face if there is no local copy", value=True)
manip, manip_error, manip_saved_thresholds = load_manipulation(save_dir, allow_hub)
test_manip = load_test_manipulation(save_dir)

st.sidebar.markdown("**Loaded**")
st.sidebar.markdown(
    f"{'✅' if bert else '❌'} BERTweet" + (f" · `{bert['device']}`" if bert else f" — {bert_error}") + "  \n"
    f"{'✅' if tfidf else '❌'} TF-IDF models (8)  \n"
    f"{'✅' if metrics else '❌'} metrics.json  \n"
    f"{'✅' if test_pred is not None else '❌'} test_predictions.csv  \n"
    f"{'✅' if manip else '❌'} DistilRoBERTa (emotions → manipulation)" + ("" if manip else f" — {manip_error}")
)
if bert is not None and test_pred is not None:
    check = bert_self_check(bert, test_pred, f"{save_dir}|{bert['device']}")
    if check is not None:
        if check["agree"] >= 0.95:
            st.sidebar.success(f"BERTweet self-check: {check['agree']:.0%} of {check['n']} test tweets "
                               "match the notebook's predictions.")
        else:
            env, trained = bert["env"], bert.get("trained_env") or {}
            diffs = [f"{k}: here {env[k]}, in the notebook {trained[k]}" for k in env if k in trained and trained[k] != env[k]]
            st.sidebar.error(
                f"BERTweet self-check failed: only {check['agree']:.0%} of {check['n']} test "
                f"tweets match (max. probability difference {check['max_prob_diff'] or float('nan'):.2f}). The model gets "
                "a different input here or runs differently than in the notebook, so its answers do not match the metrics.\n\n"
                f"Answer distribution here: {check['live_distribution']}; in the notebook: {check['saved_distribution']}.\n\n"
                + ("Environment differences: " + "; ".join(diffs) + ".\n\n" if diffs else "")
                + ("Weights NOT loaded from the checkpoint (randomly initialised): "
                   + "; ".join(f"{k}: {', '.join(v[:6])}" for k, v in bert["loading_problems"].items()) + ".\n\n"
                   if bert.get("loading_problems") else "All model weights were loaded from the checkpoint.\n\n")
                + f"Tokenizer files: {', '.join(bert.get('tokenizer_files', []))}. Tokens of a test text: "
                  f"`{' '.join(bert['tokenizer'].tokenize('@user check this https://t.co/x 😍 Borderlands'))}`\n\n"
                + ("The `emoji` package is not installed (`pip install emoji`).\n\n" if not env["emoji"] else "")
                + f"Environment: transformers {env['transformers']}, torch {env['torch']}, tokenizer "
                  f"{env['tokenizer']}, device {bert['device']}. Try \"BERTweet on CPU only\" and the "
                  "transformers version from the notebook."
            )

if tfidf and tfidf["sklearn_mismatch"]:
    st.sidebar.warning(f"The models were saved with scikit-learn {tfidf['meta']['sklearn_version']}, "
                       "but another version is installed: loading may give warnings or errors.")

# Entities seen in training: from the TF-IDF metadata, otherwise from the saved test predictions
if tfidf:
    KNOWN_ENTITIES = list(tfidf["meta"]["known_entities"])
elif test_pred is not None:
    KNOWN_ENTITIES = sorted(test_pred["Entity"].astype(str).unique())
else:
    KNOWN_ENTITIES = []

index = tfidf_model_index(tfidf) if tfidf else {}
available_models = ([BERT_NAME] if bert else []) + list(index)

if not available_models and not metrics and manip is None:
    st.title("Entity-level Twitter Sentiment")
    st.error(f"No saved models in the folder `{save_dir}`.")
    st.markdown(
        "1. Run the notebook `NLPcoursework_BERTweet.ipynb` end to end (sections 6.5, 8.3 and 8.6 save everything to `saved_models/`).\n"
        "2. On Colab, download the archive from section 10 and unpack it next to `app.py`.\n"
        "3. Restart: `streamlit run app.py`."
    )
    st.stop()

default_models = [m for m in available_models if m == BERT_NAME]
if tfidf:
    best = tfidf["meta"].get("best_entity_aware")
    default_models += [k for k, (v, n) in index.items() if v == "entity" and n == best]
default_models = default_models or available_models[:1]

st.title("Entity-level Twitter Sentiment")
st.caption("Sentiment of a tweet towards a given entity (game, brand, company): "
           "fine-tuned BERTweet vs classical TF-IDF models.")

tab_predict, tab_metrics, tab_errors, tab_manip = st.tabs(
    ["🔮 Model check", "📊 Metrics", "🔍 Test-set errors", "🧪 Manipulation"]
)

# ----------------------------------------------------------------------------------------------
# Tab 1: single tweet
# ----------------------------------------------------------------------------------------------
with tab_predict:
    if not available_models:
        st.info("No models loaded: only the saved metrics are available.")
    else:
        example = st.selectbox("Example", list(EXAMPLES))
        ex_text, ex_entity = EXAMPLES[example]

        col_text, col_entity = st.columns([3, 2])
        with col_text:
            tweet = st.text_area("Tweet", value=ex_text, height=130, key=f"tweet_{example}",
                                 placeholder="Type an English tweet…")
        with col_entity:
            entity_key, pills_key = f"entity_{example}", f"entity_pills_{example}"
            # Initial values go through session_state (not value=/default=), because the callbacks below
            # change both widgets; Streamlit warns when a widget gets a default and a session_state value.
            st.session_state.setdefault(entity_key, ex_entity)
            st.session_state.setdefault(pills_key, [e for e in split_entities(ex_entity) if e in KNOWN_ENTITIES])
            entity_text = st.text_input(
                "Entity (several separated by commas)", key=entity_key,
                on_change=sync_pills_from_text, args=(entity_key, pills_key),
                help="Pick entities with the buttons below or type your own. BERTweet understands any entity. "
                     "The TF-IDF models know only the 32 entities of the training data; for an unknown entity "
                     "only the text features are used.",
            )

        if KNOWN_ENTITIES:
            st.pills(
                f"Training entities ({len(KNOWN_ENTITIES)}): click to select",
                KNOWN_ENTITIES, selection_mode="multi", key=pills_key,
                on_change=sync_text_from_pills, args=(entity_key, pills_key),
            )

        chosen = st.multiselect("Models", available_models, default=default_models)
        run = st.button("Predict", type="primary", disabled=not tweet.strip() or not entity_text.strip())

        if run:
            entities = split_entities(entity_text)
            summary = []
            for entity in entities:
                if len(entities) > 1:
                    st.subheader(f"Entity: {entity}")
                cols = st.columns(min(len(chosen), 3) or 1)
                for i, name in enumerate(chosen):
                    res = run_model(name, [tweet], [entity], tfidf, bert, index)
                    pred, scores = res["pred"][0], res["scores"][0]
                    summary.append({"Entity": entity, "Model": name, "Prediction": pred,
                                    "Confidence": float(scores.max())})
                    with cols[i % len(cols)]:
                        with st.container(border=True):
                            st.markdown(f"**{name}**")
                            color = LABEL_COLORS.get(pred, "#333")
                            st.markdown(f"<span style='font-size:1.6rem;font-weight:600;color:{color}'>{pred}</span>",
                                        unsafe_allow_html=True)
                            st.plotly_chart(prob_chart(res["labels"], scores, res["calibrated"]),
                                            width="stretch", key=f"p_{entity}_{name}")
                            if not res["calibrated"]:
                                st.caption("LinearSVC gives no probabilities: softmax of the decision scores is shown.")
                            if "known" in res and not res["known"][0]:
                                st.caption("⚠️ Entity not seen in training: only the text features are used.")
                            with st.expander("What the model sees"):
                                if "tokens" in res:
                                    st.code(" ".join(res["tokens"][0]) or "(empty)", language=None)
                                else:
                                    st.code(res["model_input"], language=None)
            if len(summary) > 1:
                st.markdown("**Summary**")
                st.dataframe(pd.DataFrame(summary).style.format({"Confidence": "{:.1%}"}),
                             hide_index=True, width="stretch")
            if manip is not None:
                d = ThresholdDecisionLayer(manip_config()).decide(
                    tweet, manip_emotions(manip, (tweet,), manip.model_name)[0])
                icon = "🚩" if d.label == MANIPULATIVE else "✅"
                st.info(f"{icon} **Manipulation: {d.label}** · score {d.score:.2f} "
                        f"(emotion {d.dominant_emotion}, pressure {d.pressure:.2f}, rule {d.rule_score:.2f}) · "
                        f"`{d.rule}` — {reason_en(d, manip_config())}. "
                        "Details on the \"Manipulation\" tab.")

# ----------------------------------------------------------------------------------------------
# Tab 2: metrics
# ----------------------------------------------------------------------------------------------
with tab_metrics:
    if not metrics:
        st.info("No `metrics.json`. Run section 8.6 of the notebook.")
    else:
        labels = metrics["labels"]
        table = pd.DataFrame({
            name: {"Type": m["kind"], "Val accuracy": m["validation_accuracy"], "Val macro-F1": m["validation_macro_f1"],
                   "Test accuracy": m["test_accuracy"], "Test macro-F1": m["test_macro_f1"],
                   "Test weighted-F1": m["test_weighted_f1"]}
            for name, m in metrics["models"].items()
        }).T.sort_values("Test macro-F1", ascending=False)
        num_cols = ["Val accuracy", "Val macro-F1", "Test accuracy", "Test macro-F1", "Test weighted-F1"]
        table[num_cols] = table[num_cols].astype(float)

        best_classic = table[table["Type"] != "Transformer"].iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        if BERT_NAME in table.index:
            b = table.loc[BERT_NAME]
            c1.metric("BERTweet · test accuracy", f"{b['Test accuracy']:.2%}",
                      f"{b['Test accuracy'] - best_classic['Test accuracy']:+.2%} vs best TF-IDF")
            c2.metric("BERTweet · test macro-F1", f"{b['Test macro-F1']:.2%}",
                      f"{b['Test macro-F1'] - best_classic['Test macro-F1']:+.2%} vs best TF-IDF")
        c3.metric("Best TF-IDF · macro-F1", f"{best_classic['Test macro-F1']:.2%}", best_classic.name,
                  delta_color="off")
        sizes = metrics.get("split_sizes", {})
        c4.metric("Test set", f"{sizes.get('test', 0):,}".replace(",", " "),
                  f"train {sizes.get('train', 0):,} · val {sizes.get('validation', 0):,}".replace(",", " "),
                  delta_color="off")

        st.subheader("Model comparison")
        st.dataframe(table.style.format({c: "{:.4f}" for c in num_cols})
                     .background_gradient(subset=["Test accuracy", "Test macro-F1"], cmap="Greens"),
                     width="stretch")

        long = table.reset_index(names="Model").melt(
            id_vars=["Model", "Type"], value_vars=["Test accuracy", "Test macro-F1"], var_name="Metric")
        fig = px.bar(long, x="value", y="Model", color="Metric", barmode="group", orientation="h",
                     text=long["value"].map(lambda v: f"{v:.3f}"),
                     color_discrete_sequence=["#4a78c2", "#e08a3c"])
        fig.update_layout(height=60 + 46 * len(table), margin=dict(l=0, r=20, t=10, b=0),
                          yaxis=dict(categoryorder="array", categoryarray=list(table.index[::-1]), title=None),
                          xaxis=dict(range=[0, 1], title=None), legend_title=None)
        st.plotly_chart(fig, width="stretch")

        st.subheader("Model details (test set)")
        sel = st.selectbox("Model", list(table.index), key="metrics_model")
        m = metrics["models"][sel]
        left, right = st.columns([1, 1])
        with left:
            st.markdown("**Classification report**")
            st.dataframe(report_table(m["classification_report"], labels).style.format(
                {"precision": "{:.4f}", "recall": "{:.4f}", "f1-score": "{:.4f}"}), width="stretch")
            per_class = pd.DataFrame({lab: m["classification_report"][lab] for lab in labels}).T.reset_index(names="Class")
            fig = px.bar(per_class.melt(id_vars="Class", value_vars=["precision", "recall", "f1-score"]),
                         x="Class", y="value", color="variable", barmode="group",
                         color_discrete_sequence=["#9db7e0", "#4a78c2", "#1f3f73"])
            fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(range=[0, 1], title=None),
                              xaxis_title=None, legend_title=None)
            st.plotly_chart(fig, width="stretch")
        with right:
            normalize = st.toggle("Normalise by true class", value=True)
            st.plotly_chart(confusion_chart(m["confusion_matrix"], labels, normalize), width="stretch")

        history = metrics["models"].get(BERT_NAME, {}).get("history")
        if history:
            st.subheader("BERTweet training")
            h = pd.DataFrame(history)
            best_epoch = metrics["models"][BERT_NAME].get("best_epoch")
            hl, hr = st.columns(2)
            with hl:
                fig = px.line(h, x="epoch", y=["train_loss", "val_loss"], markers=True)
                fig.update_layout(height=300, title="Loss", legend_title=None, margin=dict(l=0, r=0, t=40, b=0),
                                  xaxis=dict(dtick=1))
                st.plotly_chart(fig, width="stretch")
            with hr:
                fig = px.line(h, x="epoch", y=["val_accuracy", "val_macro_f1"], markers=True)
                fig.update_layout(height=300, title="Validation metrics", legend_title=None,
                                  margin=dict(l=0, r=0, t=40, b=0), xaxis=dict(dtick=1))
                if best_epoch:
                    fig.add_vline(x=best_epoch, line_dash="dash", line_color="#888",
                                  annotation_text=f"best epoch {best_epoch}")
                st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------------------------
# Tab 3: test-set errors
# ----------------------------------------------------------------------------------------------
with tab_errors:
    if test_pred is None:
        st.info("No `test_predictions.csv`. Run section 8.6 of the notebook.")
    else:
        pred_models = [c.split(" :: ", 1)[1] for c in test_pred.columns if c.startswith("pred :: ")]
        model_sel = st.selectbox("Model", pred_models,
                                 index=pred_models.index(BERT_NAME) if BERT_NAME in pred_models else 0,
                                 key="errors_model")
        df = test_pred[["Entity", "Tweet", "Sentiment"]].copy()
        df["Prediction"] = test_pred[f"pred :: {model_sel}"]
        prob_cols = [c for c in test_pred.columns if c.startswith("prob_") and c.endswith(f" :: {model_sel}")]
        if prob_cols:
            df["Confidence"] = test_pred[prob_cols].max(axis=1)
        df["Correct"] = df["Sentiment"] == df["Prediction"]

        # Accuracy per entity, this model vs the others
        st.markdown("**Accuracy by entity**")
        compare_with = st.multiselect("Compare with", [m for m in pred_models if m != model_sel],
                                      default=[m for m in pred_models if m != model_sel][:1])
        acc = pd.DataFrame({
            name: (test_pred["Sentiment"] == test_pred[f"pred :: {name}"]).groupby(test_pred["Entity"]).mean()
            for name in [model_sel, *compare_with]
        }).sort_values(model_sel)
        fig = px.bar(acc.reset_index(names="Entity").melt(id_vars="Entity", var_name="Model", value_name="accuracy"),
                     x="accuracy", y="Entity", color="Model", barmode="group", orientation="h")
        fig.update_layout(height=max(400, 22 * len(acc) * (1 + len(compare_with))), margin=dict(l=0, r=0, t=10, b=0),
                          yaxis=dict(categoryorder="array", categoryarray=list(acc.index), title=None),
                          xaxis=dict(range=[0, 1], tickformat=".0%", title=None), legend_title=None)
        st.plotly_chart(fig, width="stretch")

        st.markdown("**Examples**")
        f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
        ent_filter = f1.multiselect("Entity", sorted(df["Entity"].unique()))
        true_filter = f2.multiselect("True class", sorted(df["Sentiment"].unique()))
        pred_filter = f3.multiselect("Predicted class", sorted(df["Prediction"].unique()))
        only_errors = f4.toggle("Errors only", value=True)
        query = st.text_input("Search in tweet text", "")

        view = df
        if ent_filter:
            view = view[view["Entity"].isin(ent_filter)]
        if true_filter:
            view = view[view["Sentiment"].isin(true_filter)]
        if pred_filter:
            view = view[view["Prediction"].isin(pred_filter)]
        if only_errors:
            view = view[~view["Correct"]]
        if query:
            view = view[view["Tweet"].str.contains(query, case=False, na=False, regex=False)]
        if "Confidence" in view:
            view = view.sort_values("Confidence", ascending=False)

        subset = df[df["Entity"].isin(ent_filter)] if ent_filter else df
        st.caption(f"Showing {len(view)} of {len(df)} rows · model accuracy: {df['Correct'].mean():.2%} on the whole test set"
                   + (f", {subset['Correct'].mean():.2%} on the selected entities" if ent_filter else ""))
        col_cfg = {"Tweet": st.column_config.TextColumn(width="large")}
        if "Confidence" in view:
            col_cfg["Confidence"] = st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")
        st.dataframe(view.head(500), hide_index=True, width="stretch", column_config=col_cfg, height=420)

# ----------------------------------------------------------------------------------------------
# Tab 4: manipulation detection from emotions
# ----------------------------------------------------------------------------------------------
with tab_manip:
    st.markdown(
        "**DistilRoBERTa-base emotions + Rule-based Threshold Decision Layer.** The model detects 7 emotions of the text. "
        "From them it computes the *emotional pressure* (fear + anger + disgust + 0.5·surprise), the outrage level "
        "(anger + disgust), fear and calmness (neutral). The threshold layer compares them with thresholds and checks "
        "for rhetorical techniques that exploit the emotion (name calling, urgency, calls to action, conspiracy). "
        "An emotion by itself is not manipulation: an angry complaint without such techniques stays *Not manipulative*."
    )
    if manip is None:
        st.warning(f"Detector not loaded: {manip_error}. Run section 9 of the notebook "
                   "or enable the Hugging Face download in the sidebar.")
    else:
        st.caption(f"Emotion model: `{manip.model_name}` · device `{manip.device}`")
        manip_config()  # puts the default thresholds into session_state before the sliders are created
        with st.expander("⚙️ Emotion thresholds", expanded=False):
            st.caption("The thresholds apply to everything at once: the text check and the test-set statistics below.")
            s1, s2, s3 = st.columns(3)
            with s1:
                st.slider("fear_threshold — fear (R2)", 0.1, 1.0, key="mt_fear_threshold", step=0.01)
                st.slider("outrage_threshold — anger+disgust (R3)", 0.1, 1.0, key="mt_outrage_threshold", step=0.01)
                st.slider("neutral_max — calm text (R1)", 0.2, 1.0, key="mt_neutral_max", step=0.01)
            with s2:
                st.slider("pressure_high — strong pressure (R4)", 0.5, 1.0, key="mt_pressure_high", step=0.01)
                st.slider("pressure_low — no pressure (R5)", 0.0, 0.6, key="mt_pressure_low", step=0.01)
                st.slider("pressure_high_rule_min — minimum rule score for R4", 0.0, 1.0,
                          key="mt_pressure_high_rule_min", step=0.05)
            with s3:
                st.slider("alpha — weight of emotions in the gray zone (R6)", 0.0, 1.0, key="mt_alpha", step=0.05)
                st.slider("combined_threshold (R6)", 0.1, 0.95, key="mt_combined_threshold", step=0.01)
                st.number_input("min_words (R0)", 1, 20, key="mt_min_words")
            if st.button("Reset thresholds"):
                for k in list(st.session_state):
                    if k.startswith("mt_"):
                        del st.session_state[k]
                st.rerun()
        cfg = manip_config()
        layer = ThresholdDecisionLayer(cfg)

        st.subheader("Text check")
        m_example = st.selectbox("Example", list(MANIP_EXAMPLES), key="manip_example")
        m_text = st.text_area("Text", value=MANIP_EXAMPLES[m_example], height=110, key=f"manip_text_{m_example}",
                              placeholder="Type an English tweet…")
        if m_text.strip():
            emo = manip_emotions(manip, (m_text,), manip.model_name)[0]
            d = layer.decide(m_text, emo)
            color = "#c0392b" if d.label == MANIPULATIVE else "#2e9e5b"
            st.markdown(f"<span style='font-size:1.7rem;font-weight:600;color:{color}'>{d.label}</span>"
                        f"&nbsp;&nbsp;<code>{d.rule}</code>", unsafe_allow_html=True)
            st.markdown(f"**Why:** {reason_en(d, cfg)}")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Dominant emotion", d.dominant_emotion, f"{d.emotions[d.dominant_emotion]:.0%}", delta_color="off")
            k2.metric("Emotional pressure", f"{d.pressure:.2f}")
            k3.metric("Rule score", f"{d.rule_score:.2f}")
            k4.metric("Final score", f"{d.score:.2f}")
            c_emo, c_thr = st.columns(2)
            with c_emo:
                st.markdown("**Emotions (DistilRoBERTa)**")
                st.plotly_chart(emotion_chart(d.emotions), width="stretch")
            with c_thr:
                st.markdown("**Features and thresholds**")
                st.plotly_chart(threshold_chart(d, cfg), width="stretch")
            st.markdown("**Rhetorical cues in the text**")
            st.markdown(f"<div style='line-height:1.9;font-size:1.05rem'>{highlight(m_text, d.fired)}</div>",
                        unsafe_allow_html=True)
            if d.fired:
                st.dataframe(pd.DataFrame([{"Cue": cue_en(f["cue"]), "Weight": f["weight"],
                                            "Phrases": ", ".join(map(str, f["matches"]))} for f in d.fired]),
                             hide_index=True, width="stretch")
            else:
                st.caption("No rule fired.")

        st.divider()
        st.subheader("Detector comparison")
        st.caption("The main method (DistilRoBERTa emotions + threshold layer) next to the two other approaches from section 9.7 "
                   "of the notebook: a propaganda detection model and zero-shot NLI. The models are downloaded from "
                   "Hugging Face only when ticked.")
        b1, b2, b3 = st.columns([1, 1, 1])
        use_kinds = []
        if b1.checkbox(f"{BASELINES['propaganda']['title']} ({BASELINES['propaganda']['note']})", key="use_propaganda"):
            use_kinds.append("propaganda")
        if b2.checkbox(f"{BASELINES['nli']['title']} ({BASELINES['nli']['note']})", key="use_nli"):
            use_kinds.append("nli")
        cmp_threshold = b3.slider("Threshold for PropagandaDetection and NLI", 0.05, 0.95, 0.5, 0.05, key="cmp_threshold")

        if m_text.strip():
            rows = [{"Method": "DistilRoBERTa emotions + threshold layer", "Compared value": "final score",
                     "Value": d.score, "Threshold": None, "Decision": d.label, "Explanation": f"{d.rule}: {reason_en(d, cfg)}"}]
            for kind in use_kinds:
                det, err = load_baseline(kind)
                info = BASELINES[kind]
                if det is None:
                    st.warning(f"{info['title']} could not be loaded: {err}")
                    continue
                prob = baseline_probs(det, (m_text,), kind)[0]
                rows.append({"Method": info["title"], "Compared value": info["score"], "Value": prob,
                             "Threshold": cmp_threshold, "Decision": threshold_label(prob, cmp_threshold),
                             "Explanation": f"{info['score']} = {prob:.2f} {'≥' if prob >= cmp_threshold else '<'} "
                                          f"{cmp_threshold:.2f}"})
            cmp = pd.DataFrame(rows)
            st.dataframe(cmp, hide_index=True, width="stretch", column_config={
                "Value": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                "Threshold": st.column_config.NumberColumn(format="%.2f"),
                "Explanation": st.column_config.TextColumn(width="large"),
            })
            if len(cmp) > 1 and cmp["Decision"].nunique() > 1:
                st.caption("⚠️ The detectors disagree.")

        control_cmp, control_summary = load_control_comparison(save_dir)
        if control_summary is not None:
            st.markdown("**Control set from the notebook (24 tweets, section 9.7)**")
            st.caption("The set is small and hand-written: a behaviour check, not a quality metric.")
            st.dataframe(control_summary, width="stretch")
            if control_cmp is not None:
                with st.expander("Decisions per tweet"):
                    pred_cols = [c for c in control_cmp.columns if c.startswith("pred :: ")]
                    view = control_cmp.rename(columns={c: c.split(" :: ", 1)[1] for c in pred_cols})

                    pred_names = {c.split(" :: ", 1)[1] for c in pred_cols}

                    def _mark(row):
                        return ["background-color: #fde2e2" if col in pred_names and row[col] != row["label"] else ""
                                for col in row.index]

                    st.dataframe(view.style.apply(_mark, axis=1), hide_index=True, width="stretch",
                                 column_config={"Tweet": st.column_config.TextColumn(width="large")})
                    st.caption("Red: detector errors.")
        else:
            st.caption("The control-set comparison appears after running section 9.7 of the notebook.")

        st.divider()
        st.subheader("Test set")
        if test_manip is None or not set(EMOTIONS) <= set(test_manip.columns):
            st.info("No `manipulation/test_manipulation.csv` with emotions: run sections 9.5–9.6 of the notebook.")
        else:
            texts = tuple(test_manip["Tweet"].astype(str))
            signals = manip_rule_signals(texts)
            emotions_list = test_manip[list(EMOTIONS)].to_dict("records")
            decisions = layer.decide_many(texts, emotions_list, signals)
            tm = test_manip[["Entity", "Tweet", "Sentiment"]].copy()
            tm["Emotion"] = [x.dominant_emotion for x in decisions]
            tm["pressure"] = [x.pressure for x in decisions]
            tm["rule_score"] = [x.rule_score for x in decisions]
            tm["score"] = [x.score for x in decisions]
            tm["Decision"] = [x.label for x in decisions]
            tm["Branch"] = [x.rule for x in decisions]
            tm["Cues"] = [", ".join(f["cue"] for f in x.fired) for x in decisions]
            flagged = tm["Decision"] == MANIPULATIVE

            q1, q2, q3 = st.columns(3)
            q1.metric("Flagged as Manipulative", f"{flagged.mean():.2%}",
                      f"{flagged.mean() - (test_manip['manipulation'] == MANIPULATIVE).mean():+.2%} vs saved thresholds",
                      delta_color="off")
            q2.metric("Emotions only (pressure ≥ 0.5)", f"{(tm['pressure'] >= 0.5).mean():.2%}")
            q3.metric("Tweets", f"{len(tm):,}".replace(",", " "))
            st.caption("The dataset has no manipulation labels, so these are descriptive statistics, not quality metrics.")

            g1, g2 = st.columns(2)
            with g1:
                prof = (test_manip[list(EMOTIONS)].groupby(tm["Decision"]).mean().T
                        .reset_index(names="emotion").melt(id_vars="emotion", var_name="Decision", value_name="probability"))
                fig = px.bar(prof, x="probability", y="emotion", color="Decision", barmode="group", orientation="h",
                             color_discrete_map={MANIPULATIVE: "#c0392b", NOT_MANIPULATIVE: "#2e9e5b"})
                fig.update_layout(height=330, margin=dict(l=0, r=0, t=30, b=0), title="Mean emotions",
                                  legend_title=None, yaxis_title=None)
                st.plotly_chart(fig, width="stretch")
            with g2:
                branch = tm.groupby(["Branch", "Decision"]).size().rename("tweets").reset_index()
                fig = px.bar(branch, x="tweets", y="Branch", color="Decision", orientation="h",
                             color_discrete_map={MANIPULATIVE: "#c0392b", NOT_MANIPULATIVE: "#2e9e5b"})
                fig.update_layout(height=330, margin=dict(l=0, r=0, t=30, b=0), title="Which branch decided",
                                  legend_title=None, yaxis=dict(categoryorder="category descending", title=None))
                st.plotly_chart(fig, width="stretch")

            g3, g4 = st.columns(2)
            with g3:
                ct = pd.crosstab(tm["Sentiment"], tm["Emotion"], normalize="index")
                fig = px.imshow(ct, text_auto=".2f", color_continuous_scale="Blues", aspect="auto")
                fig.update_layout(height=280, margin=dict(l=0, r=0, t=30, b=0), coloraxis_showscale=False,
                                  title="Dominant emotion by sentiment")
                st.plotly_chart(fig, width="stretch")
            with g4:
                ct = pd.crosstab(tm["Sentiment"], tm["Decision"], normalize="index")
                fig = px.imshow(ct, text_auto=".2f", color_continuous_scale="Oranges", aspect="auto")
                fig.update_layout(height=280, margin=dict(l=0, r=0, t=30, b=0), coloraxis_showscale=False,
                                  title="Manipulation by sentiment")
                st.plotly_chart(fig, width="stretch")

            share = flagged.groupby(tm["Entity"]).mean().sort_values()
            fig = px.bar(x=share.values, y=share.index, orientation="h", labels={"x": "share Manipulative", "y": ""})
            fig.update_traces(marker_color="#c45a3c")
            fig.update_layout(height=max(350, 18 * len(share)), margin=dict(l=0, r=0, t=30, b=0),
                              title="Share of manipulative tweets by entity", xaxis_tickformat=".0%")
            st.plotly_chart(fig, width="stretch")

            cues = tm["Cues"].str.split(", ").explode().replace("", np.nan).dropna().value_counts()
            if len(cues):
                st.markdown("**Cue frequency:** " + " · ".join(f"`{k}` {v}" for k, v in cues.items()))

            e1, e2, e3, e4, e5 = st.columns([1.2, 2, 1, 1, 1])
            lab_f = e1.selectbox("Decision", ["all", MANIPULATIVE, NOT_MANIPULATIVE], index=1)
            ent_f = e2.multiselect("Entity", sorted(tm["Entity"].unique()), key="manip_ent")
            emo_f = e3.multiselect("Emotion", list(EMOTIONS))
            br_f = e4.multiselect("Branch", sorted(tm["Branch"].unique()))
            min_score = e5.slider("Min. score", 0.0, 1.0, 0.0, 0.05)
            view = tm
            if lab_f != "all":
                view = view[view["Decision"] == lab_f]
            if ent_f:
                view = view[view["Entity"].isin(ent_f)]
            if emo_f:
                view = view[view["Emotion"].isin(emo_f)]
            if br_f:
                view = view[view["Branch"].isin(br_f)]
            view = view[view["score"] >= min_score].sort_values("score", ascending=False)
            st.caption(f"Showing {min(len(view), 500)} of {len(view)}")
            st.dataframe(view.head(500), hide_index=True, width="stretch", height=420, column_config={
                "Tweet": st.column_config.TextColumn(width="large"),
                "score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                "pressure": st.column_config.NumberColumn(format="%.2f"),
            })

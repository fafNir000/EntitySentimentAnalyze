"""Manipulative / Not manipulative classification of tweets from their EMOTIONS.

Pipeline
1. DistilRoBERTa-base emotion classifier (`j-hartmann/emotion-english-distilroberta-base`) gives the
   probabilities of 7 emotions: anger, disgust, fear, joy, neutral, sadness, surprise.
2. From them the "emotional pressure" is computed — the emotions manipulative texts play on:
       pressure = fear + anger + disgust + 0.5 * surprise        (clipped to [0, 1])
   and the dominant emotion, the outrage level (anger + disgust) and the calmness (neutral).
3. Rule-based cues of manipulative rhetoric (name calling, fear/urgency wording, bandwagon, calls to action,
   conspiracy, CAPS ...) confirm that the emotion is *used* to push the reader: an angry complaint has
   high anger but no such cues and is not manipulative.
4. ThresholdDecisionLayer applies thresholds on the emotions (fear, outrage, neutral, pressure) in a fixed
   order and returns the label with the branch that decided and a readable reason.

Also two other detectors for comparison: IDA-SERICS/PropagandaDetection and zero-shot NLI (BART-MNLI).

Used by NLPcoursework_BERTweet.ipynb (section 9) and app.py.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"
EMOTIONS = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")
PRESSURE_WEIGHTS = {"fear": 1.0, "anger": 1.0, "disgust": 1.0, "surprise": 0.5}
MANIPULATIVE, NOT_MANIPULATIVE = "Manipulative", "Not manipulative"


# ------------------------------------------------------------------------------------------------
# 1. Rule-based cues
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Cue:
    name: str
    description: str
    weight: float
    pattern: re.Pattern


def _words(*phrases):
    return re.compile(r"\b(?:" + "|".join(phrases) + r")\b", re.IGNORECASE)


CUES = (
    Cue("name_calling", "Name calling / insults", 0.35, _words(
        r"idiots?", r"morons?", r"stupid", r"dumb", r"clowns?", r"losers?", r"liars?", r"frauds?",
        r"scam(?:mers?)?", r"sheep(?:le)?", r"brainwashed", r"pathetic", r"traitors?", r"thie(?:f|ves)",
        r"corrupt", r"greedy", r"shills?", r"snakes?")),
    Cue("loaded_language", "Emotionally loaded language", 0.2, _words(
        r"disgusting", r"disgrace(?:ful)?", r"outrage(?:ous)?", r"shameful", r"evil", r"toxic",
        r"garbage", r"trash", r"ruin(?:ed|ing|s)? (?:everything|the game|it for)", r"catastroph(?:e|ic)",
        r"disaster", r"betray(?:ed|al)?", r"horrific", r"nightmare", r"rip(?:ping)? (?:us|you|people) off")),
    Cue("fear_urgency", "Fear and urgency", 0.3, _words(
        r"before it'?s too late", r"act now", r"last chance", r"hurry", r"don'?t wait", r"time is running out",
        r"while you still can", r"you(?:'ll| will) regret", r"wake up", r"dangerous", r"warning",
        r"urgent(?:ly)?", r"or else")),
    Cue("bandwagon", "Bandwagon (appeal to the majority)", 0.25, _words(
        r"everyone(?: knows| is)?", r"everybody(?: knows| is)?", r"nobody (?:cares|believes|wants)",
        r"no one (?:cares|believes|wants)", r"all (?:the )?(?:smart|real) (?:people|gamers|fans)",
        r"millions of (?:people|users|players)", r"the whole (?:world|internet)", r"people are (?:leaving|quitting)")),
    Cue("black_and_white", "Black-and-white wording, absolutes", 0.15, _words(
        r"only an?", r"the only", r"always", r"never", r"100 ?%", r"literally (?:the )?(?:worst|best)",
        r"no exceptions?", r"either .{1,40} or", r"there is no other")),
    Cue("call_to_action", "Call to action", 0.3, _words(
        r"boycott", r"(?:re)?tweet this", r"share (?:this|before)", r"spread the word", r"unfollow",
        r"stop (?:buying|playing|supporting|using)", r"don'?t (?:buy|support|trust|believe)", r"cancel (?:your|it)",
        r"uninstall", r"sign the petition", r"tell (?:everyone|your friends)")),
    Cue("conspiracy", "Conspiracy framing", 0.3, _words(
        r"they don'?t want you to (?:know|see)", r"open your eyes", r"the truth (?:is|about)", r"cover[- ]?up",
        r"(?:mainstream )?media (?:lies|won'?t tell)", r"hidden agenda", r"wake up people", r"do your (?:own )?research",
        r"what they(?:'re| are) hiding", r"rigged")),
)

CAPS_WORD = re.compile(r"\b[A-Z]{3,}\b")
MULTI_PUNCT = re.compile(r"[!?]{2,}")
URL_OR_USER = re.compile(r"https?://\S+|www\.\S+|pic\.\S+|@\w+|#\w+")
NON_SHOUT_CAPS = {"USA", "PS4", "PS5", "GTA", "NFL", "NBA", "FIFA", "COD", "RPG", "FPS", "DLC", "LOL",
                  "OMG", "WTF", "BTW", "IMO", "TBH", "HTTP", "HTTPS", "AMD", "CEO", "EA", "PC", "TV", "UK"}


def content_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']{2,}", URL_OR_USER.sub(" ", text))


def rule_signals(text: str) -> dict:
    """Return the rule score in [0, 1] and every cue that fired (with the matched phrases)."""
    text = str(text)
    fired = []
    for cue in CUES:
        matches = sorted({m.group(0).strip() for m in cue.pattern.finditer(text)}, key=str.lower)
        if matches:
            # the second and further distinct matches of one cue add a little, but much less than the first
            weight = cue.weight * (1 + 0.25 * min(len(matches) - 1, 2))
            fired.append({"cue": cue.name, "description": cue.description, "weight": round(weight, 3),
                          "matches": matches})

    words = content_words(text)
    caps = [w for w in CAPS_WORD.findall(text) if w not in NON_SHOUT_CAPS]
    if caps and (len(caps) >= 2 or len(words) <= 12):
        fired.append({"cue": "shouting", "description": "CAPS (shouting)", "weight": 0.15 if len(caps) == 1 else 0.2,
                      "matches": caps[:5]})
    punct = MULTI_PUNCT.findall(text)
    if punct:
        fired.append({"cue": "exclamations", "description": "Repeated !!! / ???", "weight": 0.1,
                      "matches": punct[:3]})

    score = min(1.0, sum(f["weight"] for f in fired))
    return {"rule_score": round(score, 4), "fired": fired, "n_words": len(words)}


# Which rhetorical cues confirm which emotion is used manipulatively
FEAR_CUES = {"fear_urgency", "call_to_action", "conspiracy", "bandwagon"}
OUTRAGE_CUES = {"name_calling", "call_to_action", "bandwagon", "black_and_white", "conspiracy"}


def emotional_pressure(emotions: dict) -> float:
    return round(min(1.0, sum(w * emotions.get(e, 0.0) for e, w in PRESSURE_WEIGHTS.items())), 4)


# ------------------------------------------------------------------------------------------------
# 2. Threshold decision layer on emotions
# ------------------------------------------------------------------------------------------------
@dataclass
class ThresholdConfig:
    min_words: int = 4                     # R0: shorter texts are not judged ...
    short_text_rule_override: float = 0.75  #     ... unless the rhetorical cues are very strong
    neutral_max: float = 0.60              # R1: neutral >= this -> calm, informational text
    calm_rule_override: float = 0.60       #     ... unless the cues are strong
    fear_threshold: float = 0.45           # R2: fear >= this + fear cue -> scare tactics
    outrage_threshold: float = 0.55        # R3: anger + disgust >= this + outrage cue -> outrage / demonisation
    pressure_high: float = 0.85            # R4: extreme pressure ...
    pressure_high_rule_min: float = 0.30   #     ... with at least some cues
    pressure_low: float = 0.25             # R5: little pressure -> Not manipulative
    alpha: float = 0.50                    # R6 gray zone: alpha * pressure + (1 - alpha) * rule_score
    combined_threshold: float = 0.62

    def to_dict(self):
        return asdict(self)


@dataclass
class Decision:
    label: str
    score: float              # final manipulation score in [0, 1]
    pressure: float           # emotional pressure
    dominant_emotion: str
    emotions: dict
    rule_score: float
    rule: str                 # branch of the decision layer that fired
    reason: str
    fired: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


class ThresholdDecisionLayer:
    """Thresholds on emotions, checked in order; the first branch that matches decides."""

    def __init__(self, config: ThresholdConfig | None = None):
        self.config = config or ThresholdConfig()

    def decide(self, text: str, emotions: dict, signals: dict | None = None) -> Decision:
        c = self.config
        sig = signals or rule_signals(text)
        r = sig["rule_score"]
        cues = {f["cue"] for f in sig["fired"]}
        emotions = {e: round(float(emotions.get(e, 0.0)), 4) for e in EMOTIONS}
        pressure = emotional_pressure(emotions)
        fear, outrage, neutral = emotions["fear"], emotions["anger"] + emotions["disgust"], emotions["neutral"]
        dominant = max(emotions, key=emotions.get)
        combined = round(c.alpha * pressure + (1 - c.alpha) * r, 4)

        def make(label, rule, reason, score=combined):
            return Decision(label, round(score, 4), pressure, dominant, emotions, r, rule, reason, sig["fired"])

        if sig["n_words"] < c.min_words:
            if r >= c.short_text_rule_override:
                return make(MANIPULATIVE, "R0_short_but_strong_cues",
                            f"Short text, but strong rhetorical cues (rule={r:.2f})")
            return make(NOT_MANIPULATIVE, "R0_too_short",
                        f"Text too short ({sig['n_words']} < {c.min_words} words)")
        if neutral >= c.neutral_max and r < c.calm_rule_override:
            return make(NOT_MANIPULATIVE, "R1_calm",
                        f"Calm text: neutral={neutral:.2f} ≥ {c.neutral_max:.2f}, few cues (rule={r:.2f})")
        if fear >= c.fear_threshold and cues & FEAR_CUES:
            return make(MANIPULATIVE, "R2_fear_appeal",
                        f"Fear appeal: fear={fear:.2f} ≥ {c.fear_threshold:.2f} + {', '.join(sorted(cues & FEAR_CUES))}",
                        score=max(combined, fear))
        if outrage >= c.outrage_threshold and cues & OUTRAGE_CUES:
            return make(MANIPULATIVE, "R3_outrage_appeal",
                        f"Outrage appeal: anger+disgust={outrage:.2f} ≥ {c.outrage_threshold:.2f} + "
                        f"{', '.join(sorted(cues & OUTRAGE_CUES))}", score=max(combined, outrage))
        if pressure >= c.pressure_high and r >= c.pressure_high_rule_min:
            return make(MANIPULATIVE, "R4_extreme_pressure",
                        f"Extreme emotional pressure: pressure={pressure:.2f} ≥ {c.pressure_high:.2f}, "
                        f"rule={r:.2f} ≥ {c.pressure_high_rule_min:.2f}")
        if pressure <= c.pressure_low:
            return make(NOT_MANIPULATIVE, "R5_low_pressure",
                        f"Little pressure: pressure={pressure:.2f} ≤ {c.pressure_low:.2f} (dominant: {dominant})")
        label = MANIPULATIVE if combined >= c.combined_threshold else NOT_MANIPULATIVE
        sign = "≥" if label == MANIPULATIVE else "<"
        return make(label, "R6_gray_zone",
                    f"Gray zone: {c.alpha:.2f}·pressure + {1 - c.alpha:.2f}·rule = {combined:.2f} {sign} "
                    f"{c.combined_threshold:.2f}")

    def decide_many(self, texts, emotions_list, signals=None):
        signals = signals or [None] * len(texts)
        return [self.decide(t, e, s) for t, e, s in zip(texts, emotions_list, signals)]


def tune_thresholds(texts, emotions_list, y_true, grid=None):
    """Grid search of the main emotion thresholds by macro-F1 on a labelled sample
    (labels "Manipulative" / "Not manipulative"). Do not evaluate on the same sample."""
    from itertools import product

    from sklearn.metrics import f1_score

    grid = grid or {"fear_threshold": [0.3, 0.45, 0.6], "outrage_threshold": [0.4, 0.55, 0.7],
                    "neutral_max": [0.5, 0.6, 0.75], "combined_threshold": [0.5, 0.62, 0.75]}
    keys = list(grid)
    signals = [rule_signals(t) for t in texts]
    best = (-1.0, None)
    for values in product(*(grid[k] for k in keys)):
        cfg = ThresholdConfig(**dict(zip(keys, values)))
        pred = [d.label for d in ThresholdDecisionLayer(cfg).decide_many(texts, emotions_list, signals)]
        f1 = f1_score(y_true, pred, average="macro", zero_division=0)
        if f1 > best[0]:
            best = (f1, cfg)
    return best[1], best[0]


# ------------------------------------------------------------------------------------------------
# 3. DistilRoBERTa emotion model
# ------------------------------------------------------------------------------------------------
class ManipulationDetector:
    """DistilRoBERTa emotions -> ThresholdDecisionLayer."""

    def __init__(self, model_name_or_path=DEFAULT_MODEL_NAME, config: ThresholdConfig | None = None,
                 device=None, max_length=256):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path).to(self.device).eval()
        self.labels = [str(self.model.config.id2label[i]).lower() for i in range(self.model.config.num_labels)]
        missing = set(EMOTIONS) - set(self.labels)
        if missing:
            raise ValueError(f"The model has no emotions {missing}; labels: {self.labels}")
        self.max_length = max_length
        self.layer = ThresholdDecisionLayer(config)
        self.model_name = str(model_name_or_path)

    def emotion_probs(self, texts, batch_size=64):
        """List of {emotion: probability} for every text."""
        texts = [str(t) for t in texts]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tokenizer(texts[i:i + batch_size], truncation=True, max_length=self.max_length,
                                     padding=True, return_tensors="pt").to(self.device)
                probs = self.torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().tolist()
                out.extend({lab: round(p, 4) for lab, p in zip(self.labels, row)} for row in probs)
        return out

    def predict(self, texts, batch_size=64):
        if isinstance(texts, str):
            texts = [texts]
        return self.layer.decide_many(texts, self.emotion_probs(texts, batch_size))

    def save(self, directory):
        """Model weights + tokenizer + thresholds, so the detector can be reloaded offline."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(directory / "model")
        self.tokenizer.save_pretrained(directory / "model")
        (directory / "decision_config.json").write_text(json.dumps({
            "source_model": self.model_name,
            "thresholds": self.layer.config.to_dict(),
        }, indent=2))

    @classmethod
    def load(cls, directory, device=None):
        directory = Path(directory)
        meta = json.loads((directory / "decision_config.json").read_text())
        detector = cls(directory / "model", ThresholdConfig(**meta["thresholds"]), device=device)
        detector.model_name = meta.get("source_model", str(directory))
        return detector


# ------------------------------------------------------------------------------------------------
# 4. Other detectors, for comparison (same models as in notebook section 9.7)
# ------------------------------------------------------------------------------------------------
PROPAGANDA_MODEL = "IDA-SERICS/PropagandaDetection"   # DistilBERT fine-tuned for propaganda detection
NLI_MODEL = "facebook/bart-large-mnli"                # zero-shot classification through NLI
NLI_LABELS = ("manipulative", "not manipulative")
NLI_TEMPLATE = "This tweet is {}."


def _pipeline_device(device=None):
    import torch

    if device is not None:
        return device
    return 0 if torch.cuda.is_available() else -1


class PropagandaBaseline:
    """P(PROPAGANDA) from IDA-SERICS/PropagandaDetection; Manipulative if P >= threshold."""

    name = "IDA-SERICS PropagandaDetection"

    def __init__(self, model_name=PROPAGANDA_MODEL, device=None, threshold=0.5):
        from transformers import pipeline

        self.clf = pipeline("text-classification", model=model_name, device=_pipeline_device(device))
        self.threshold = threshold
        labels = {str(l).upper() for l in self.clf.model.config.id2label.values()}
        self.positive = next(l for l in labels if "PROP" in l and not l.startswith("NO"))

    def probs(self, texts, batch_size=32):
        results = self.clf([str(t) for t in texts], top_k=None, truncation=True, batch_size=batch_size)
        return [round(next(r["score"] for r in res if str(r["label"]).upper() == self.positive), 4)
                for res in results]


class NLIBaseline:
    """Zero-shot NLI (BART-large-MNLI): P("manipulative") vs "not manipulative"; Manipulative if P >= threshold."""

    name = "BART-MNLI zero-shot"

    def __init__(self, model_name=NLI_MODEL, device=None, threshold=0.5,
                 labels=NLI_LABELS, template=NLI_TEMPLATE):
        from transformers import pipeline

        self.clf = pipeline("zero-shot-classification", model=model_name, device=_pipeline_device(device))
        self.threshold, self.labels, self.template = threshold, list(labels), template

    def probs(self, texts, batch_size=16):
        results = self.clf([str(t) for t in texts], candidate_labels=self.labels,
                           hypothesis_template=self.template, batch_size=batch_size)
        if isinstance(results, dict):
            results = [results]
        return [round(dict(zip(r["labels"], r["scores"]))[self.labels[0]], 4) for r in results]


def threshold_label(prob, threshold=0.5):
    return MANIPULATIVE if prob >= threshold else NOT_MANIPULATIVE

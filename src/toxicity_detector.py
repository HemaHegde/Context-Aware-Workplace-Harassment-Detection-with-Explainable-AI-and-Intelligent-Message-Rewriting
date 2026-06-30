"""
ToxicityDetector — Thin wrapper around the fine-tuned multi-task BERT model.

Consolidates toxicity detection logic that was previously duplicated between
app.py and evaluate_rewriter.py into a single, reusable module.

Usage:
    from src.toxicity_detector import ToxicityDetector
    detector = ToxicityDetector(model, tokenizer, threshold_engine)
    result = detector.detect("You are an idiot.")
"""

import os
import sys
import re
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    MAX_SEQ_LENGTH, DEVICE,
    TOXICITY_ID2LABEL, INTENT_ID2LABEL,
)
from src.engine.scoring import compute_final_score


# ---------------------------------------------------------------------------
# Passive-Aggressive phrase patterns — compiled once at module load
# ---------------------------------------------------------------------------
_PA_PATTERNS_RAW = [
    r"per my last (email|message|note)",
    r"as i (mentioned|said|stated|noted) (before|previously|earlier|again)",
    r"as (previously|already) mentioned",
    r"(how many times|why do i have to) (do i|i have to|must i|keep)",
    r"(i don.?t know|not sure) how many times",
    r"have to keep (repeating|explaining|saying|telling)",
    r"i('ve)? been (waiting|following up)",
    r"following up (for the|again|a (second|third|fourth|fifth))",
    r"(for the |this is the )[a-z0-9]+(st|nd|rd|th)? (time|follow.?up|reminder)",
    r"i.?ll wait for your response.{0,10}again",
    r"not sure if you missed my (previous|last|earlier)",
    r"thanks for finally",
    r"(glad|nice|great) (you could|to see you) (finally|actually|eventually)",
    r"thanks for the update.{0,10}even though",
    r"even though i didn.?t ask",
    r"thanks for your (input|thoughts|contribution).{0,20}i.?ll (be sure to|definitely|file)",
    r"(apparently|clearly) i need to spell this out",
    r"let me (try to )?(explain|describe) this in (simpler|clearer|plainer) terms",
    r"maybe check with someone more experienced",
    r"i.?ll (just )?(go ahead and )?do it myself",
    r"i.?ll (just )?redo (the )?(entire|whole|all of)",
    r"i.?ll (just )?stay late (again|to make)",
    r"since (apparently|clearly|evidently) (it|this|that|everything|i)",
    r"since it clearly needs",
    r"i hope this (email|message) finds you well.{0,40}(didn.?t|last (five|few|several|three|four)|previous)",
    r"please don.?t let me interrupt",
    r"feel free to take your time.{0,40}(deadline|anything|whenever)",
    r"must be (nice|tough|great|wonderful|lovely) to (have|work|be)",
    r"your (confidence|attention to detail) is admirable",
    r"(certainly|definitely) (unique|one way|an interesting)",
    r"that.?s certainly one way",
    r"whenever that may be",
    r"must be tough working such long hours",
    r"hard to tell$",
    r"not everyone (checks?|reads?|follows?|seems? to|bothers? to)",
    r"some of us (actually (prepared|did|finished|completed|got it done)|did our part)",
    r"as per the policy that everyone else",
    r"i would have included you.{0,30}but we needed it done",
    r"i.?m (copying|cc.?ing) your manager",
    r"it.?s not like we have a deadline",
    r"\bfor once\b",
    r"\bat least you tried\b",
    r"i.?m sure everyone appreciates.{0,30}(thorough|approach|unique)",
    r"priorities (have|seem to have) shifted",
    r"until someone decides? to (respond|reply|answer)",
]
_PA_COMPILED = [re.compile(p, re.IGNORECASE) for p in _PA_PATTERNS_RAW]

# Explicit toxic keyword set (narrow — only unambiguous personal insults)
_TOXIC_KEYWORDS = {
    "idiot", "idoit", "stupid", "stuipd", "pathetic", "moron", "moran", "dumb", "loser", "looser", "ugly",
    "incompetent", "useless", "trash", "clown", "fool",
    "disgusting", "crap", "suck", "sucks", "poo", "poop",
}

# Hostile emoji text representations (from emoji library preprocessing)
_HOSTILE_EMOJI_PHRASES = [
    "angry face", "smirking face", "clown face",
    "pile of poo", "thumbs down", "face vomiting", "nauseated face",
]


class ToxicityDetector:
    """
    Wraps the fine-tuned BERT multi-task model for toxicity and intent detection.

    Applies the same heuristic safety-net overrides used in the main app
    so that scores are consistent across the app, evaluation scripts,
    and the suggestion pipeline.
    """

    def __init__(self, model, tokenizer, threshold_engine):
        """
        Args:
            model: Loaded MultiTaskHarassmentModel instance.
            tokenizer: BertTokenizer instance.
            threshold_engine: ThresholdEngine instance.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.threshold_engine = threshold_engine

    def detect(self, text: str) -> dict:
        """
        Analyze a message for toxicity and intent.

        Args:
            text: Preprocessed or raw text (preprocessing is applied internally).

        Returns:
            dict with keys:
                original_text, processed_text, toxicity_probs, intent_probs,
                toxicity_score, toxicity_label, toxicity_confidence,
                intent_score, intent_label, intent_confidence,
                final_score, decision
        """
        import torch
        from src.data.preprocessing import preprocess_text

        processed = preprocess_text(text)
        encoding = self.tokenizer(
            processed,
            add_special_tokens=True,
            max_length=MAX_SEQ_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(DEVICE)
        attention_mask = encoding["attention_mask"].to(DEVICE)

        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)

        tox_probs = outputs["toxicity_probs"][0].cpu().numpy()
        intent_probs = outputs["intent_probs"][0].cpu().numpy()

        # --- Heuristic safety-net: toxic keywords ---
        lower = processed.lower()
        if (
            any(w in lower.split() for w in _TOXIC_KEYWORDS)
            or any(p in lower for p in _HOSTILE_EMOJI_PHRASES)
        ):
            if tox_probs[1] < 0.7:
                tox_probs[1] = 0.92
                tox_probs[0] = 0.08
            if np.argmax(intent_probs) == 0:
                intent_probs[0] = 0.05
                intent_probs[3] = 0.95

        # --- Heuristic safety-net: passive-aggressive phrases ---
        pa_matched = any(p.search(lower) for p in _PA_COMPILED)
        if pa_matched and np.argmax(intent_probs) == 0:
            if tox_probs[1] < 0.4:
                tox_probs[1] = 0.38
                tox_probs[0] = 0.62
            intent_probs[0] = 0.05
            intent_probs[1] = 0.02
            intent_probs[2] = 0.01
            intent_probs[3] = 0.92

        score_result = compute_final_score(tox_probs, intent_probs)
        decision = self.threshold_engine.decide(score_result["final_score"])

        return {
            "original_text": text,
            "processed_text": processed,
            "toxicity_probs": tox_probs,
            "intent_probs": intent_probs,
            **score_result,
            "decision": decision,
        }

    def get_toxicity_score(self, text: str) -> float:
        """
        Convenience method: returns only the toxicity probability (0–1).
        Used as a callback in the suggestion pipeline.
        """
        return float(self.detect(text)["toxicity_score"])

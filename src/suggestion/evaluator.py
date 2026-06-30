"""
PipelineEvaluator — Consolidated evaluation metrics for the suggestion pipeline.

Provides a single, reusable class with all metrics used to evaluate and compare
rewriting models across the pipeline:

  - Toxicity Reduction %
  - Semantic Similarity (TF-IDF cosine)
  - Professionalism Score (heuristic vocabulary + structural analysis)
  - Readability Score (Flesch Reading Ease adapted for short texts)
  - Inference Time (ms)

Replaces the scattered metric functions previously in evaluate_rewriter.py.
"""

import os
import sys
import time
import re
from typing import Callable, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class PipelineEvaluator:
    """
    Centralized evaluation metrics for comparing rewriting models.

    All metric methods are static so they can be used without instantiation
    where convenience is needed.
    """

    # ------------------------------------------------------------------
    # PROFESSIONALISM: formal vocabulary lists
    # ------------------------------------------------------------------
    # Words/phrases that signal professional, constructive communication
    _PROFESSIONAL_INDICATORS = {
        "recommend", "suggest", "encourage", "address", "review", "consider",
        "align", "collaborate", "discuss", "evaluate", "improve", "enhance",
        "opportunity", "feedback", "constructive", "professional", "actionable",
        "meeting", "schedule", "concern", "clarify", "communicate", "priority",
        "objective", "milestone", "deliverable", "quality", "standards",
        "expectations", "revisions", "improvements", "effectiveness",
        "accountability", "responsibility", "commitment", "contribution",
        "approach", "solution", "moving forward", "next steps", "align on",
        "follow up", "revisit", "further", "additional", "benefit",
    }

    # Words that signal toxic / informal / non-professional communication
    _INFORMAL_INDICATORS = {
        "idiot", "stupid", "pathetic", "moron", "dumb", "loser", "ugly",
        "incompetent", "useless", "trash", "clown", "fool", "disgusting",
        "crap", "suck", "sucks", "awful", "horrible", "terrible", "lazy",
        "ridiculous", "dumb", "waste", "liar", "jerk", "hell", "damn",
        "honestly", "seriously", "whatever", "like", "gonna", "wanna",
        "kinda", "sorta", "shut up", "get out", "fire you",
    }

    # Personal attack patterns
    _PERSONAL_ATTACK_PATTERNS = [
        re.compile(r"\byou (are|were|seem|look|sound|act)\b.{0,30}\b(idiot|stupid|incompetent|useless|pathetic|moron|fool|clown|dumb|bad|terrible|awful|horrible|wrong)\b", re.IGNORECASE),
        re.compile(r"\byou (can't|cannot|couldn't|never|don't know how to)\b", re.IGNORECASE),
        re.compile(r"\b(how|why) did (you even|you) (get|end up)\b", re.IGNORECASE),
        re.compile(r"\b(you should|you need to) (resign|quit|leave|step down)\b", re.IGNORECASE),
    ]

    # ------------------------------------------------------------------
    # METRIC: Toxicity Reduction
    # ------------------------------------------------------------------
    @staticmethod
    def toxicity_reduction(
        original_text: str,
        rewritten_text: str,
        scorer_fn: Callable[[str], float],
    ) -> dict:
        """
        Compute toxicity reduction between original and rewritten text.

        Args:
            original_text: The original (toxic) message.
            rewritten_text: The rewritten message.
            scorer_fn: Callable(text) → float toxicity score (0–1).

        Returns:
            dict with pre_tox, post_tox, reduction_pct, reduction_abs.
        """
        pre_tox = scorer_fn(original_text)
        post_tox = scorer_fn(rewritten_text)
        reduction_pct = max(0.0, (pre_tox - post_tox)) / (pre_tox + 1e-9) * 100
        reduction_abs = max(0.0, pre_tox - post_tox)
        return {
            "pre_tox": pre_tox,
            "post_tox": post_tox,
            "reduction_pct": reduction_pct,
            "reduction_abs": reduction_abs,
        }

    # ------------------------------------------------------------------
    # METRIC: Semantic Similarity
    # ------------------------------------------------------------------
    @staticmethod
    def semantic_similarity(original_text: str, rewritten_text: str) -> float:
        """
        Compute TF-IDF cosine similarity between original and rewritten text.

        Returns a value in [0, 1] where 1 = identical content.
        """
        try:
            vectorizer = TfidfVectorizer().fit_transform([original_text, rewritten_text])
            vectors = vectorizer.toarray()
            return float(cosine_similarity([vectors[0]], [vectors[1]])[0][0])
        except Exception:
            return 0.0

    # ------------------------------------------------------------------
    # METRIC: Professionalism Score
    # ------------------------------------------------------------------
    @classmethod
    def professionalism_score(cls, text: str) -> float:
        """
        Heuristic professionalism score (0–1).

        This score quantitatively measures how suitable a message is for a corporate 
        or professional environment using a weighted multi-component heuristic.
        It is designed to penalize toxicity, informal slang, and personal attacks, 
        while rewarding constructive, polite, and action-oriented vocabulary.

        Scoring components:
          1. Formal vocabulary ratio (up to +0.40): 
             Measures the presence of constructive words (e.g., "collaborate", "align", "review").
             Formula: formal_ratio = min(1.0, pro_hits / (total_words * 0.15)) * 0.40
          2. Absence of informal/toxic vocabulary (up to +0.30):
             Penalizes unprofessional slang or mild toxicity (e.g., "stupid", "lazy", "shut up").
             Formula: (1.0 - min(1.0, informal_hits * 0.5)) * 0.30
          3. Absence of direct personal attacks (up to +0.20):
             Uses regex patterns to detect directed hostility (e.g., "you are incompetent").
             Score is +0.20 if clean, 0.0 if any attack pattern is matched.
          4. Structural quality (up to +0.10):
             Rewards proper sentence casing and termination (+0.05 for capital start, 
             +0.05 for proper end punctuation like '.', '!', or '?').

        A score of 1.0 indicates maximally professional and highly constructive communication.
        For a more detailed breakdown, refer to docs/professionalism_score.md.
        """
        if not text or not text.strip():
            return 0.0

        words = text.lower().split()
        if not words:
            return 0.0

        word_set = set(words)

        # Component 1: Formal vocabulary presence (up to 0.40)
        pro_hits = len(word_set & cls._PROFESSIONAL_INDICATORS)
        formal_ratio = min(1.0, pro_hits / max(1, len(word_set) * 0.15))
        component_1 = formal_ratio * 0.40

        # Component 2: Absence of informal/toxic vocabulary (0.30 if clean)
        informal_hits = len(word_set & cls._INFORMAL_INDICATORS)
        informal_penalty = min(1.0, informal_hits * 0.5)
        component_2 = (1.0 - informal_penalty) * 0.30

        # Component 3: Absence of personal attacks (0.20 if clean)
        has_personal_attack = any(p.search(text) for p in cls._PERSONAL_ATTACK_PATTERNS)
        component_3 = 0.0 if has_personal_attack else 0.20

        # Component 4: Structural quality (0.10)
        structure = 0.0
        if text[0].isupper():
            structure += 0.05
        if text.rstrip()[-1] in ".!?":
            structure += 0.05
        component_4 = structure

        return round(component_1 + component_2 + component_3 + component_4, 4)

    # ------------------------------------------------------------------
    # METRIC: Readability Score
    # ------------------------------------------------------------------
    @staticmethod
    def readability_score(text: str) -> float:
        """
        Simplified Flesch Reading Ease adapted for short workplace messages (0–1).

        Flesch RE = 206.835 - 1.015*(words/sentences) - 84.6*(syllables/words)
        Clamped to [0, 100] then normalized to [0, 1].
        Higher = easier to read = better for workplace communication.
        """
        if not text or not text.strip():
            return 0.0

        # Sentence count
        sentences = re.split(r"[.!?]+", text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        num_sentences = max(1, len(sentences))

        # Word count
        words = re.findall(r"\b[a-zA-Z]+\b", text)
        num_words = max(1, len(words))

        # Syllable count (simplified: count vowel groups)
        def count_syllables(word: str) -> int:
            word = word.lower()
            vowels = re.findall(r"[aeiou]+", word)
            count = len(vowels)
            if word.endswith("e") and count > 1:
                count -= 1
            return max(1, count)

        num_syllables = sum(count_syllables(w) for w in words)

        # Flesch formula
        flesch = (
            206.835
            - 1.015 * (num_words / num_sentences)
            - 84.6 * (num_syllables / num_words)
        )

        # Clamp to [0, 100] and normalize to [0, 1]
        flesch_clamped = max(0.0, min(100.0, flesch))
        return round(flesch_clamped / 100.0, 4)

    # ------------------------------------------------------------------
    # METRIC: Inference Time & Hardware Usage
    # ------------------------------------------------------------------
    @staticmethod
    def measure_inference_hardware(fn: Callable, *args, **kwargs) -> tuple:
        """
        Measure inference time (ms), CPU usage (%), and Memory delta (MB) of a callable.

        Args:
            fn: The function to time/measure.
            *args, **kwargs: Arguments to pass to fn.

        Returns:
            (result, elapsed_ms, cpu_percent, memory_delta_mb) tuple.
        """
        import psutil
        process = psutil.Process(os.getpid())
        
        # Prime the CPU measurement
        process.cpu_percent(interval=None)
        mem_before = process.memory_info().rss

        start = time.perf_counter()
        result = fn(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        cpu_percent = process.cpu_percent(interval=None)
        mem_after = process.memory_info().rss
        memory_delta_mb = max(0, (mem_after - mem_before)) / (1024 * 1024)

        return result, elapsed_ms, cpu_percent, memory_delta_mb

    # ------------------------------------------------------------------
    # CONVENIENCE: Full evaluation for a single text
    # ------------------------------------------------------------------
    @classmethod
    def evaluate_rewrite(
        cls,
        original_text: str,
        rewritten_text: str,
        scorer_fn: Optional[Callable[[str], float]] = None,
        latency_ms: float = 0.0,
        cpu_percent: float = 0.0,
        memory_delta_mb: float = 0.0,
    ) -> dict:
        """
        Compute all metrics for a (original, rewritten) text pair.

        Args:
            original_text: The source message.
            rewritten_text: The rewritten message.
            scorer_fn: Optional toxicity scorer; if None, toxicity metrics are skipped.
            latency_ms: Pre-measured inference time in ms.
            cpu_percent: Pre-measured CPU usage.
            memory_delta_mb: Pre-measured RAM delta.

        Returns:
            dict with all computed metric values.
        """
        metrics = {
            "original": original_text,
            "rewrite": rewritten_text,
            "similarity": cls.semantic_similarity(original_text, rewritten_text),
            "professionalism": cls.professionalism_score(rewritten_text),
            "readability": cls.readability_score(rewritten_text),
            "latency_ms": latency_ms,
            "cpu_percent": cpu_percent,
            "memory_delta_mb": memory_delta_mb,
        }

        if scorer_fn is not None:
            tox = cls.toxicity_reduction(original_text, rewritten_text, scorer_fn)
            metrics.update(tox)
        else:
            metrics.update({
                "pre_tox": None,
                "post_tox": None,
                "reduction_pct": None,
                "reduction_abs": None,
            })

        return metrics

    # ------------------------------------------------------------------
    # CONVENIENCE: Aggregate over a list of results
    # ------------------------------------------------------------------
    @staticmethod
    def aggregate(results: list) -> dict:
        """
        Compute mean values for all numeric metrics across a list of result dicts.

        Args:
            results: List of dicts returned by evaluate_rewrite().

        Returns:
            dict with mean values for each numeric metric.
        """
        if not results:
            return {}

        numeric_keys = ["similarity", "professionalism", "readability", "latency_ms",
                        "cpu_percent", "memory_delta_mb",
                        "reduction_pct", "reduction_abs", "pre_tox", "post_tox"]

        aggregated = {}
        for key in numeric_keys:
            values = [r[key] for r in results if r.get(key) is not None]
            aggregated[key] = float(np.mean(values)) if values else None

        return aggregated

"""
Threshold-based Decision Engine for the Workplace Harassment Detection System.

Applies the following rules:
    - score < 0.3  → ALLOW  (message is safe)
    - 0.3 ≤ score ≤ 0.6 → WARN   (message may be inappropriate)
    - score > 0.6  → BLOCK  (message is blocked)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ALLOW_THRESHOLD, WARN_THRESHOLD


class Decision:
    """Represents a threshold engine decision."""
    
    ALLOW = "ALLOW"
    WARN = "WARN"
    BLOCK = "BLOCK"
    
    # Color codes for display
    COLORS = {
        "ALLOW": "#2ecc71",   # Green
        "WARN": "#f39c12",    # Orange
        "BLOCK": "#e74c3c",   # Red
    }
    
    # Emoji indicators
    EMOJIS = {
        "ALLOW": "✅",
        "WARN": "⚠️",
        "BLOCK": "🚫",
    }
    
    # Descriptions
    DESCRIPTIONS = {
        "ALLOW": "Message is appropriate for the workplace.",
        "WARN": "Message may be inappropriate. Consider revising.",
        "BLOCK": "Message contains harassment and should not be sent.",
    }
    
    def __init__(self, decision: str, score: float):
        self.decision = decision
        self.score = score
        self.color = self.COLORS[decision]
        self.emoji = self.EMOJIS[decision]
        self.description = self.DESCRIPTIONS[decision]
    
    def __repr__(self):
        return f"Decision({self.emoji} {self.decision}, score={self.score:.3f})"
    
    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "score": self.score,
            "color": self.color,
            "emoji": self.emoji,
            "description": self.description,
        }


class ThresholdEngine:
    """
    Threshold-based decision engine.
    
    Takes a final harassment score and produces an ALLOW / WARN / BLOCK decision.
    
    Args:
        allow_threshold: Upper bound for ALLOW (exclusive).
        warn_threshold: Upper bound for WARN (inclusive).
    """
    
    def __init__(
        self,
        allow_threshold: float = ALLOW_THRESHOLD,
        warn_threshold: float = WARN_THRESHOLD,
    ):
        self.allow_threshold = allow_threshold
        self.warn_threshold = warn_threshold
    
    def decide(self, score: float) -> Decision:
        """
        Make a decision based on the harassment score.
        
        Args:
            score: Final harassment score (0 to 1).
            
        Returns:
            Decision object with decision type, score, and metadata.
        """
        if score < self.allow_threshold:
            return Decision(Decision.ALLOW, score)
        elif score <= self.warn_threshold:
            return Decision(Decision.WARN, score)
        else:
            return Decision(Decision.BLOCK, score)
    
    def __repr__(self):
        return (
            f"ThresholdEngine(allow<{self.allow_threshold}, "
            f"warn≤{self.warn_threshold}, block>{self.warn_threshold})"
        )

"""
Scoring engine for the Workplace Harassment Detection System.

Computes the final harassment score using a weighted combination
of toxicity probability and intent risk score.

Formula:
    Final Score = (0.6 × toxicity_score) + (0.4 × intent_score)
"""

import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    TOXICITY_WEIGHT, INTENT_WEIGHT,
    INTENT_RISK_SCORES, INTENT_ID2LABEL,
)


def compute_toxicity_score(toxicity_probs: np.ndarray) -> float:
    """
    Compute toxicity score from model probabilities.
    
    The toxicity score is simply P(toxic), which is the probability
    assigned to the 'toxic' class (index 1).
    
    Args:
        toxicity_probs: Array of shape [2] with [P(non-toxic), P(toxic)].
        
    Returns:
        Toxicity score between 0 and 1.
    """
    if isinstance(toxicity_probs, torch.Tensor):
        toxicity_probs = toxicity_probs.cpu().numpy()
    
    # P(toxic) is at index 1
    return float(toxicity_probs[1])


def compute_intent_score(intent_probs: np.ndarray) -> float:
    """
    Compute intent risk score from model probabilities.
    
    The intent score is a weighted sum of intent probabilities
    and their associated risk levels:
        - neutral → 0.0
        - sarcasm → 0.5
        - passive_aggressive → 0.7
        - harassment → 1.0
    
    Score = Σ P(intent_i) × risk_score(intent_i)
    
    Args:
        intent_probs: Array of shape [4] with probabilities for each intent.
        
    Returns:
        Intent risk score between 0 and 1.
    """
    if isinstance(intent_probs, torch.Tensor):
        intent_probs = intent_probs.cpu().numpy()
    
    score = 0.0
    for idx, prob in enumerate(intent_probs):
        intent_name = INTENT_ID2LABEL[idx]
        risk = INTENT_RISK_SCORES.get(intent_name, 0.0)
        score += float(prob) * risk
    
    return score


def compute_final_score(
    toxicity_probs: np.ndarray,
    intent_probs: np.ndarray,
    toxicity_weight: float = TOXICITY_WEIGHT,
    intent_weight: float = INTENT_WEIGHT,
) -> dict:
    """
    Compute the final combined harassment score.
    
    Formula:
        Final Score = (toxicity_weight × tox_score) + (intent_weight × intent_score)
    
    Args:
        toxicity_probs: Array of shape [2] with toxicity probabilities.
        intent_probs: Array of shape [4] with intent probabilities.
        toxicity_weight: Weight for toxicity component (default: 0.6).
        intent_weight: Weight for intent component (default: 0.4).
        
    Returns:
        Dictionary containing:
            - toxicity_score: Raw toxicity score
            - intent_score: Raw intent risk score
            - final_score: Combined weighted score
            - toxicity_label: Predicted toxicity class name
            - intent_label: Predicted intent class name
            - toxicity_confidence: Confidence of toxicity prediction
            - intent_confidence: Confidence of intent prediction
    """
    if isinstance(toxicity_probs, torch.Tensor):
        toxicity_probs = toxicity_probs.cpu().numpy()
    if isinstance(intent_probs, torch.Tensor):
        intent_probs = intent_probs.cpu().numpy()
    
    tox_score = compute_toxicity_score(toxicity_probs)
    intent_score = compute_intent_score(intent_probs)
    
    final_score = (toxicity_weight * tox_score) + (intent_weight * intent_score)
    final_score = min(max(final_score, 0.0), 1.0)  # Clamp to [0, 1]
    
    # Get predicted labels
    tox_pred_idx = int(np.argmax(toxicity_probs))
    intent_pred_idx = int(np.argmax(intent_probs))
    
    from config import TOXICITY_ID2LABEL
    
    return {
        "toxicity_score": tox_score,
        "intent_score": intent_score,
        "final_score": final_score,
        "toxicity_label": TOXICITY_ID2LABEL[tox_pred_idx],
        "intent_label": INTENT_ID2LABEL[intent_pred_idx],
        "toxicity_confidence": float(toxicity_probs[tox_pred_idx]),
        "intent_confidence": float(intent_probs[intent_pred_idx]),
    }

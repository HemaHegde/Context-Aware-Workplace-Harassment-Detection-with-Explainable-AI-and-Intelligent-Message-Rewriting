"""
Evaluation metrics for the Workplace Harassment Detection System.

Provides:
- Accuracy, Precision, Recall, F1 Score computation
- Per-class and macro/weighted metrics
- Classification report generation
- Confusion matrix visualization
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TOXICITY_LABELS, INTENT_LABELS, MODEL_DIR


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_name: str = "task",
    label_names: list = None,
) -> dict:
    """
    Compute comprehensive classification metrics.
    
    Args:
        y_true: True labels (integer-encoded).
        y_pred: Predicted labels (integer-encoded).
        task_name: Name of the task (for logging).
        label_names: List of label names.
        
    Returns:
        Dictionary with accuracy, precision, recall, f1 (macro and per-class).
    """
    metrics = {
        f"{task_name}_accuracy": accuracy_score(y_true, y_pred),
        f"{task_name}_precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        f"{task_name}_recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        f"{task_name}_f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        f"{task_name}_f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    
    # Per-class F1
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    if label_names:
        for i, name in enumerate(label_names):
            if i < len(per_class_f1):
                metrics[f"{task_name}_f1_{name}"] = per_class_f1[i]
    
    return metrics


def generate_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_name: str = "task",
    label_names: list = None,
) -> str:
    """
    Generate a detailed classification report.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        task_name: Name of the task.
        label_names: List of label names.
        
    Returns:
        Formatted classification report string.
    """
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(label_names))) if label_names else None,
        target_names=label_names,
        digits=4,
        zero_division=0,
    )
    
    header = f"\n{'='*60}\n{task_name.upper()} CLASSIFICATION REPORT\n{'='*60}\n"
    return header + report


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_name: str = "task",
    label_names: list = None,
    save_dir: str = None,
) -> str:
    """
    Plot and save a confusion matrix heatmap.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        task_name: Name of the task.
        label_names: List of label names.
        save_dir: Directory to save the plot.
        
    Returns:
        Path to saved plot image.
    """
    save_dir = save_dir or MODEL_DIR
    os.makedirs(save_dir, exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred,
                          labels=list(range(len(label_names))) if label_names else None)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
        ax=ax,
    )
    ax.set_title(f"{task_name} - Confusion Matrix", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, f"{task_name}_confusion_matrix.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"Confusion matrix saved to: {save_path}")
    return save_path


def evaluate_model(
    toxicity_true: np.ndarray,
    toxicity_pred: np.ndarray,
    intent_true: np.ndarray,
    intent_pred: np.ndarray,
    save_dir: str = None,
) -> dict:
    """
    Full evaluation pipeline for both tasks.
    
    Args:
        toxicity_true: True toxicity labels.
        toxicity_pred: Predicted toxicity labels.
        intent_true: True intent labels.
        intent_pred: Predicted intent labels.
        save_dir: Directory to save reports and plots.
        
    Returns:
        Combined metrics dictionary.
    """
    save_dir = save_dir or MODEL_DIR
    
    # Compute metrics for both tasks
    tox_metrics = compute_metrics(
        toxicity_true, toxicity_pred,
        task_name="toxicity",
        label_names=TOXICITY_LABELS,
    )
    
    intent_metrics = compute_metrics(
        intent_true, intent_pred,
        task_name="intent",
        label_names=INTENT_LABELS,
    )
    
    # Print classification reports
    tox_report = generate_classification_report(
        toxicity_true, toxicity_pred,
        task_name="Toxicity Classification",
        label_names=TOXICITY_LABELS,
    )
    print(tox_report)
    
    intent_report = generate_classification_report(
        intent_true, intent_pred,
        task_name="Intent Classification",
        label_names=INTENT_LABELS,
    )
    print(intent_report)
    
    # Plot confusion matrices
    plot_confusion_matrix(
        toxicity_true, toxicity_pred,
        task_name="toxicity",
        label_names=TOXICITY_LABELS,
        save_dir=save_dir,
    )
    
    plot_confusion_matrix(
        intent_true, intent_pred,
        task_name="intent",
        label_names=INTENT_LABELS,
        save_dir=save_dir,
    )
    
    # Combine all metrics
    all_metrics = {**tox_metrics, **intent_metrics}
    
    # Save metrics to JSON
    metrics_path = os.path.join(save_dir, "evaluation_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"Toxicity F1 (macro):  {tox_metrics['toxicity_f1_macro']:.4f}")
    print(f"Intent F1 (macro):    {intent_metrics['intent_f1_macro']:.4f}")
    print(f"Toxicity Accuracy:    {tox_metrics['toxicity_accuracy']:.4f}")
    print(f"Intent Accuracy:      {intent_metrics['intent_accuracy']:.4f}")
    
    return all_metrics

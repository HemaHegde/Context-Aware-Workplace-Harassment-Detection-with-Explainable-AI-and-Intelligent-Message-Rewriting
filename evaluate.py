"""
Standalone Evaluation Script for Workplace Harassment Detection System.

Loads the best saved model and evaluates it on the test set.
Generates classification reports, confusion matrices, and metric summaries.

Usage:
    python evaluate.py            # Full evaluation (slow on CPU)
    python evaluate.py --quick    # Quick evaluation (~50 batches, for CPU testing)
"""

import os
import sys
import argparse
import torch
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    DEVICE, MODEL_DIR, BATCH_SIZE,
    TOXICITY_LABELS, INTENT_LABELS,
    TOXICITY_ID2LABEL, INTENT_ID2LABEL,
)
from src.data.dataset import create_dataloaders
from src.models.harassment_model import MultiTaskHarassmentModel, load_model
from src.utils.metrics import evaluate_model


def main():
    parser = argparse.ArgumentParser(description="Evaluate Harassment Detection Model")
    parser.add_argument("--quick", action="store_true",
                        help="Run quick evaluation on ~50 batches (for CPU testing)")
    args = parser.parse_args()

    print("=" * 60)
    print("  EVALUATION - Workplace Harassment Detection")
    print("=" * 60)
    
    if DEVICE.type == "cpu":
        print("\n[!] Running on CPU -- this will be slower than GPU.")
    else:
        print(f"\n[OK] Running on: {DEVICE}")
    
    # Load best model
    model_path = os.path.join(MODEL_DIR, "best_model.pt")
    
    if not os.path.exists(model_path):
        print(f"\n[X] No trained model found at: {model_path}")
        print("Please run 'python train.py' first to train the model.")
        return
    
    print(f"\nLoading model from: {model_path}")
    model = load_model(model_path, device=DEVICE)
    
    params = model.get_num_parameters()
    print(f"Model parameters: {params['total']:,}")
    
    # Create test DataLoader
    print("\nLoading test data...")
    _, _, test_loader = create_dataloaders(batch_size=BATCH_SIZE)
    
    total_batches = len(test_loader)
    max_batches = 50 if args.quick else total_batches
    
    if args.quick:
        print(f"\n>> Quick mode: evaluating {max_batches} of {total_batches} batches")
    
    # Evaluate
    print(f"\nRunning evaluation on test set ({max_batches} batches)...")
    
    all_tox_preds = []
    all_tox_labels = []
    all_intent_preds = []
    all_intent_labels = []
    
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, total=max_batches, desc="Evaluating")):
            if i >= max_batches:
                break
            
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            
            outputs = model(input_ids, attention_mask)
            
            tox_preds = torch.argmax(outputs["toxicity_probs"], dim=-1).cpu().numpy()
            intent_preds = torch.argmax(outputs["intent_probs"], dim=-1).cpu().numpy()
            
            all_tox_preds.extend(tox_preds)
            all_tox_labels.extend(batch["toxicity_label"].numpy())
            all_intent_preds.extend(intent_preds)
            all_intent_labels.extend(batch["intent_label"].numpy())
    
    print(f"\nEvaluated {len(all_tox_labels)} samples total.")
    
    metrics = evaluate_model(
        toxicity_true=np.array(all_tox_labels),
        toxicity_pred=np.array(all_tox_preds),
        intent_true=np.array(all_intent_labels),
        intent_pred=np.array(all_intent_preds),
        save_dir=MODEL_DIR,
    )
    
    # Print final summary
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    
    target_f1 = 0.85
    tox_f1 = metrics["toxicity_f1_macro"]
    intent_f1 = metrics["intent_f1_macro"]
    
    tox_status = "[+]" if tox_f1 >= target_f1 else "[!]"
    intent_status = "[+]" if intent_f1 >= 0.80 else "[!]"
    
    print(f"\n{tox_status} Toxicity F1:  {tox_f1:.4f} (target: >={target_f1})")
    print(f"{intent_status} Intent F1:    {intent_f1:.4f} (target: >=0.80)")
    print(f"\nReports saved to: {MODEL_DIR}")
    
    if args.quick:
        print("\n[TIP] This was a quick evaluation. Run without --quick for full results.")


if __name__ == "__main__":
    main()

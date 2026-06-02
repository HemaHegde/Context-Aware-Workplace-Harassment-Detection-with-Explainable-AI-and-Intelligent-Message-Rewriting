"""
Main Training Script for Workplace Harassment Detection System.

Orchestrates the complete pipeline:
    1. Generate synthetic data
    2. Merge all datasets
    3. Create DataLoaders
    4. Initialize multi-task BERT model
    5. Train with validation + early stopping
    6. Evaluate on test set
    7. Save model + metrics

Usage:
    python train.py
"""

import os
import sys
import torch
import numpy as np
import random

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    RANDOM_SEED, DEVICE, MODEL_DIR,
    BATCH_SIZE, BERT_MODEL_NAME,
    TOXICITY_LABELS, INTENT_LABELS,
    SYNTHETIC_DATA_PATH,
)
from src.data.synthetic_generator import generate_synthetic_data
from src.data.dataset_merger import merge_datasets
from src.data.dataset import create_dataloaders
from src.models.harassment_model import MultiTaskHarassmentModel
from src.models.trainer import Trainer
from src.utils.metrics import evaluate_model


def set_seed(seed: int = RANDOM_SEED):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main():
    """Run the complete training pipeline."""
    
    print("=" * 70)
    print("  WORKPLACE HARASSMENT DETECTION SYSTEM")
    print("  Multi-Task BERT Training Pipeline")
    print("=" * 70)
    print(f"\nDevice: {DEVICE}")
    print(f"Model:  {BERT_MODEL_NAME}")
    print(f"Seed:   {RANDOM_SEED}")
    
    # Set seed
    set_seed()
    
    # ------------------------------------------------------------
    # STEP 1: Generate Synthetic Data
    # ------------------------------------------------------------
    print("\n" + "-"*60)
    print("STEP 1: Generating Synthetic Data")
    print("-"*60)
    
    if not os.path.exists(SYNTHETIC_DATA_PATH):
        generate_synthetic_data()
    else:
        print(f"Synthetic data already exists at {SYNTHETIC_DATA_PATH}")
    
    # ------------------------------------------------------------
    # STEP 2: Merge Datasets
    # ------------------------------------------------------------
    print("\n" + "-"*60)
    print("STEP 2: Merging Datasets")
    print("-"*60)
    
    merge_datasets()
    
    # ------------------------------------------------------------
    # STEP 3: Create DataLoaders
    # ------------------------------------------------------------
    print("\n" + "-"*60)
    print("STEP 3: Creating DataLoaders")
    print("-"*60)
    
    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=BATCH_SIZE,
    )
    
    # ------------------------------------------------------------
    # STEP 4: Initialize Model
    # ------------------------------------------------------------
    print("\n" + "-"*60)
    print("STEP 4: Initializing Multi-Task BERT Model")
    print("-"*60)
    
    model = MultiTaskHarassmentModel()
    
    params = model.get_num_parameters()
    print(f"  BERT backbone:    {params['bert_backbone']:>12,} params")
    print(f"  Toxicity head:    {params['toxicity_head']:>12,} params")
    print(f"  Intent head:      {params['intent_head']:>12,} params")
    print(f"  Total:            {params['total']:>12,} params")
    print(f"  Trainable:        {params['trainable']:>12,} params")
    
    # ------------------------------------------------------------
    # STEP 5: Train Model
    # ------------------------------------------------------------
    print("\n" + "-"*60)
    print("STEP 5: Training Model")
    print("-"*60)
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
    )
    
    history = trainer.train()
    
    # ------------------------------------------------------------
    # STEP 6: Evaluate on Test Set
    # ------------------------------------------------------------
    print("\n" + "-"*60)
    print("STEP 6: Evaluating on Test Set")
    print("-"*60)
    
    # Load best model
    best_model_path = os.path.join(MODEL_DIR, "best_model.pt")
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
        print(f"Loaded best model from: {best_model_path}")
    
    model.to(DEVICE)
    model.eval()
    
    # Collect predictions on test set
    all_tox_preds = []
    all_tox_labels = []
    all_intent_preds = []
    all_intent_labels = []
    
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            
            outputs = model(input_ids, attention_mask)
            
            tox_preds = torch.argmax(outputs["toxicity_probs"], dim=-1).cpu().numpy()
            intent_preds = torch.argmax(outputs["intent_probs"], dim=-1).cpu().numpy()
            
            all_tox_preds.extend(tox_preds)
            all_tox_labels.extend(batch["toxicity_label"].numpy())
            all_intent_preds.extend(intent_preds)
            all_intent_labels.extend(batch["intent_label"].numpy())
    
    # Compute metrics
    metrics = evaluate_model(
        toxicity_true=np.array(all_tox_labels),
        toxicity_pred=np.array(all_tox_preds),
        intent_true=np.array(all_intent_labels),
        intent_pred=np.array(all_intent_preds),
        save_dir=MODEL_DIR,
    )
    
    # ------------------------------------------------------------
    # DONE
    # ------------------------------------------------------------
    print(f"\n{'='*70}")
    print("  TRAINING PIPELINE COMPLETE!")
    print(f"{'='*70}")
    print(f"\nModel saved to:   {MODEL_DIR}")
    print(f"Run the app with: streamlit run app.py")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()

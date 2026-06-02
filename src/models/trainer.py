"""
Training pipeline for the Multi-Task Harassment Detection Model.

Implements:
- Combined loss (toxicity + intent cross-entropy)
- AdamW optimizer with linear warmup
- Mixed precision training (if GPU available)
- Early stopping based on validation F1
- Comprehensive per-epoch logging
- Model checkpointing
"""

import os
import sys
import time
import json
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DEVICE, LEARNING_RATE, NUM_EPOCHS, WARMUP_RATIO,
    WEIGHT_DECAY, EARLY_STOPPING_PATIENCE, MODEL_DIR,
    LOG_INTERVAL, GRADIENT_ACCUMULATION_STEPS,
    TOXICITY_ID2LABEL, INTENT_ID2LABEL,
)


class Trainer:
    """
    Trainer for the multi-task harassment detection model.
    
    Handles the complete training loop including:
    - Multi-task loss computation
    - Optimizer and scheduler management
    - Validation and early stopping
    - Checkpoint saving and loading
    - Training history logging
    
    Args:
        model: MultiTaskHarassmentModel instance.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        device: PyTorch device.
        learning_rate: Learning rate for AdamW.
        num_epochs: Maximum number of training epochs.
        warmup_ratio: Fraction of total steps for warmup.
        weight_decay: Weight decay for AdamW.
        patience: Early stopping patience (epochs).
        save_dir: Directory to save model checkpoints.
        toxicity_loss_weight: Weight for toxicity loss in combined loss.
        intent_loss_weight: Weight for intent loss in combined loss.
    """
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        device=None,
        learning_rate: float = LEARNING_RATE,
        num_epochs: int = NUM_EPOCHS,
        warmup_ratio: float = WARMUP_RATIO,
        weight_decay: float = WEIGHT_DECAY,
        patience: int = EARLY_STOPPING_PATIENCE,
        save_dir: str = None,
        toxicity_loss_weight: float = 1.0,
        intent_loss_weight: float = 1.0,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device or DEVICE
        self.num_epochs = num_epochs
        self.patience = patience
        self.save_dir = save_dir or MODEL_DIR
        self.toxicity_loss_weight = toxicity_loss_weight
        self.intent_loss_weight = intent_loss_weight
        
        # Move model to device
        self.model.to(self.device)
        
        # Loss functions
        self.toxicity_criterion = nn.CrossEntropyLoss()
        self.intent_criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        
        # Learning rate scheduler with warmup
        total_steps = len(train_loader) * num_epochs
        warmup_steps = int(total_steps * warmup_ratio)
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        
        # Mixed precision scaler (GPU only)
        self.use_amp = self.device.type == "cuda"
        self.scaler = GradScaler() if self.use_amp else None
        
        # Training history
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_toxicity_f1": [],
            "val_toxicity_f1": [],
            "train_intent_f1": [],
            "val_intent_f1": [],
            "learning_rate": [],
        }
        
        # Early stopping state
        self.best_val_f1 = 0.0
        self.epochs_without_improvement = 0
        
        # Create save directory
        os.makedirs(self.save_dir, exist_ok=True)
        
        # Print training configuration
        params = model.get_num_parameters()
        print(f"\n{'=' * 60}")
        print(f"TRAINING CONFIGURATION")
        print(f"{'=' * 60}")
        print(f"Device:              {self.device}")
        print(f"Total parameters:    {params['total']:,}")
        print(f"Trainable params:    {params['trainable']:,}")
        print(f"Learning rate:       {learning_rate}")
        print(f"Epochs:              {num_epochs}")
        print(f"Warmup steps:        {warmup_steps}")
        print(f"Total steps:         {total_steps}")
        print(f"Mixed precision:     {self.use_amp}")
        print(f"Early stop patience: {patience}")
        print(f"Save directory:      {self.save_dir}")
        print(f"{'=' * 60}\n")
    
    def _compute_loss(self, outputs: dict, batch: dict) -> tuple:
        """Compute combined multi-task loss."""
        toxicity_loss = self.toxicity_criterion(
            outputs["toxicity_logits"],
            batch["toxicity_label"].to(self.device),
        )
        intent_loss = self.intent_criterion(
            outputs["intent_logits"],
            batch["intent_label"].to(self.device),
        )
        
        combined_loss = (
            self.toxicity_loss_weight * toxicity_loss
            + self.intent_loss_weight * intent_loss
        )
        
        return combined_loss, toxicity_loss, intent_loss
    
    def _compute_f1(self, preds: np.ndarray, labels: np.ndarray) -> float:
        """Compute macro F1 score."""
        from sklearn.metrics import f1_score
        return f1_score(labels, preds, average="macro", zero_division=0)
    
    def train_epoch(self, epoch: int) -> dict:
        """
        Train for one epoch.
        
        Returns:
            Dictionary with epoch training metrics.
        """
        self.model.train()
        
        total_loss = 0.0
        total_tox_loss = 0.0
        total_intent_loss = 0.0
        all_tox_preds = []
        all_tox_labels = []
        all_intent_preds = []
        all_intent_labels = []
        
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch + 1}/{self.num_epochs} [Train]",
            leave=True,
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            
            # Forward pass (with optional mixed precision)
            if self.use_amp:
                with autocast():
                    outputs = self.model(input_ids, attention_mask)
                    loss, tox_loss, intent_loss = self._compute_loss(outputs, batch)
                
                # Backward pass with scaler
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(input_ids, attention_mask)
                loss, tox_loss, intent_loss = self._compute_loss(outputs, batch)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
            
            self.scheduler.step()
            self.optimizer.zero_grad()
            
            # Track metrics
            total_loss += loss.item()
            total_tox_loss += tox_loss.item()
            total_intent_loss += intent_loss.item()
            
            # Collect predictions
            tox_preds = torch.argmax(outputs["toxicity_probs"], dim=-1).cpu().numpy()
            intent_preds = torch.argmax(outputs["intent_probs"], dim=-1).cpu().numpy()
            
            all_tox_preds.extend(tox_preds)
            all_tox_labels.extend(batch["toxicity_label"].numpy())
            all_intent_preds.extend(intent_preds)
            all_intent_labels.extend(batch["intent_label"].numpy())
            
            # Update progress bar
            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{self.scheduler.get_last_lr()[0]:.2e}",
            })
        
        # Compute epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        tox_f1 = self._compute_f1(np.array(all_tox_preds), np.array(all_tox_labels))
        intent_f1 = self._compute_f1(np.array(all_intent_preds), np.array(all_intent_labels))
        
        return {
            "loss": avg_loss,
            "toxicity_loss": total_tox_loss / len(self.train_loader),
            "intent_loss": total_intent_loss / len(self.train_loader),
            "toxicity_f1": tox_f1,
            "intent_f1": intent_f1,
        }
    
    @torch.no_grad()
    def validate(self, epoch: int) -> dict:
        """
        Run validation.
        
        Returns:
            Dictionary with validation metrics.
        """
        self.model.eval()
        
        total_loss = 0.0
        all_tox_preds = []
        all_tox_labels = []
        all_intent_preds = []
        all_intent_labels = []
        
        progress_bar = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch + 1}/{self.num_epochs} [Val]",
            leave=True,
        )
        
        for batch in progress_bar:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            
            outputs = self.model(input_ids, attention_mask)
            loss, _, _ = self._compute_loss(outputs, batch)
            
            total_loss += loss.item()
            
            tox_preds = torch.argmax(outputs["toxicity_probs"], dim=-1).cpu().numpy()
            intent_preds = torch.argmax(outputs["intent_probs"], dim=-1).cpu().numpy()
            
            all_tox_preds.extend(tox_preds)
            all_tox_labels.extend(batch["toxicity_label"].numpy())
            all_intent_preds.extend(intent_preds)
            all_intent_labels.extend(batch["intent_label"].numpy())
        
        avg_loss = total_loss / len(self.val_loader)
        tox_f1 = self._compute_f1(np.array(all_tox_preds), np.array(all_tox_labels))
        intent_f1 = self._compute_f1(np.array(all_intent_preds), np.array(all_intent_labels))
        
        return {
            "loss": avg_loss,
            "toxicity_f1": tox_f1,
            "intent_f1": intent_f1,
        }
    
    def train(self) -> dict:
        """
        Full training loop with validation and early stopping.
        
        Returns:
            Training history dictionary.
        """
        print(f"\n{'='*60}")
        print(f"STARTING TRAINING")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        
        for epoch in range(self.num_epochs):
            epoch_start = time.time()
            
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate(epoch)
            
            epoch_time = time.time() - epoch_start
            
            # Combined validation F1 (average of both tasks)
            combined_val_f1 = (val_metrics["toxicity_f1"] + val_metrics["intent_f1"]) / 2
            
            # Log metrics
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["train_toxicity_f1"].append(train_metrics["toxicity_f1"])
            self.history["val_toxicity_f1"].append(val_metrics["toxicity_f1"])
            self.history["train_intent_f1"].append(train_metrics["intent_f1"])
            self.history["val_intent_f1"].append(val_metrics["intent_f1"])
            self.history["learning_rate"].append(self.scheduler.get_last_lr()[0])
            
            # Print epoch summary
            print("\n" + "-"*60)
            print(f"Epoch {epoch + 1}/{self.num_epochs} Summary (Time: {epoch_time:.1f}s)")
            print("-"*60)
            print(f"  Train Loss: {train_metrics['loss']:.4f} | "
                  f"Tox F1: {train_metrics['toxicity_f1']:.4f} | "
                  f"Intent F1: {train_metrics['intent_f1']:.4f}")
            print(f"  Val   Loss: {val_metrics['loss']:.4f} | "
                  f"Tox F1: {val_metrics['toxicity_f1']:.4f} | "
                  f"Intent F1: {val_metrics['intent_f1']:.4f}")
            print(f"  Combined Val F1: {combined_val_f1:.4f} | Best: {self.best_val_f1:.4f}")
            
            # Early stopping check
            if combined_val_f1 > self.best_val_f1:
                self.best_val_f1 = combined_val_f1
                self.epochs_without_improvement = 0
                self._save_checkpoint(epoch, combined_val_f1)
                print(f"  [+] New best model saved! (F1: {combined_val_f1:.4f})")
            else:
                self.epochs_without_improvement += 1
                print(f"  [!] No improvement for {self.epochs_without_improvement}/{self.patience} epochs")
                
                if self.epochs_without_improvement >= self.patience:
                    print(f"\n[-] Early stopping triggered after {epoch + 1} epochs")
                    break
        
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"TRAINING COMPLETE")
        print(f"{'='*60}")
        print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
        print(f"Best validation F1: {self.best_val_f1:.4f}")
        print(f"Model saved to: {self.save_dir}")
        
        # Save training history
        self._save_history()
        
        return self.history
    
    def _save_checkpoint(self, epoch: int, val_f1: float):
        """Save model checkpoint."""
        checkpoint_path = os.path.join(self.save_dir, "best_model.pt")
        torch.save(self.model.state_dict(), checkpoint_path)
        
        # Save metadata
        meta = {
            "epoch": epoch + 1,
            "val_f1": val_f1,
            "model_name": "MultiTaskHarassmentModel",
        }
        meta_path = os.path.join(self.save_dir, "checkpoint_meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
    
    def _save_history(self):
        """Save training history to JSON."""
        history_path = os.path.join(self.save_dir, "training_history.json")
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)
        print(f"Training history saved to: {history_path}")

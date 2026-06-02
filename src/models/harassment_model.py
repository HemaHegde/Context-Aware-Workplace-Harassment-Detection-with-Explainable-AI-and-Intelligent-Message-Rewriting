"""
Multi-Task BERT Model for Workplace Harassment Detection.

Architecture:
    - Shared backbone: bert-base-uncased
    - Toxicity head: Linear(768→256) → ReLU → Dropout → Linear(256→2)
    - Intent head: Linear(768→256) → ReLU → Dropout → Linear(256→4)
    
The [CLS] token embedding is used as the sentence representation
and fed to both classification heads simultaneously.
"""

import os
import sys
import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    BERT_MODEL_NAME,
    NUM_TOXICITY_CLASSES,
    NUM_INTENT_CLASSES,
    DROPOUT_RATE,
    DEVICE,
)


class ClassificationHead(nn.Module):
    """
    A classification head consisting of:
        Linear → ReLU → Dropout → Linear
    
    Args:
        input_dim: Input feature dimension (768 for BERT base).
        hidden_dim: Hidden layer dimension.
        num_classes: Number of output classes.
        dropout_rate: Dropout probability.
    """
    
    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 256,
        num_classes: int = 2,
        dropout_rate: float = DROPOUT_RATE,
    ):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, num_classes),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


class MultiTaskHarassmentModel(nn.Module):
    """
    Multi-task BERT model for simultaneous toxicity and intent classification.
    
    The model uses a shared BERT backbone with two separate classification
    heads. Both heads receive the [CLS] token embedding as input.
    
    Architecture:
        Input → BERT → [CLS] embedding → Dropout
                                ├── Toxicity Head → 2 classes
                                └── Intent Head → 4 classes
    
    Args:
        bert_model_name: Name of the pretrained BERT model.
        num_toxicity_classes: Number of toxicity classes (default: 2).
        num_intent_classes: Number of intent classes (default: 4).
        dropout_rate: Dropout rate for classification heads.
        freeze_bert_layers: Number of BERT layers to freeze (0 = none).
    """
    
    def __init__(
        self,
        bert_model_name: str = BERT_MODEL_NAME,
        num_toxicity_classes: int = NUM_TOXICITY_CLASSES,
        num_intent_classes: int = NUM_INTENT_CLASSES,
        dropout_rate: float = DROPOUT_RATE,
        freeze_bert_layers: int = 0,
    ):
        super().__init__()
        
        # Shared BERT backbone
        self.bert = BertModel.from_pretrained(bert_model_name)
        hidden_size = self.bert.config.hidden_size  # 768 for bert-base
        
        # Shared dropout on CLS embedding
        self.dropout = nn.Dropout(dropout_rate)
        
        # Task-specific classification heads
        self.toxicity_head = ClassificationHead(
            input_dim=hidden_size,
            hidden_dim=256,
            num_classes=num_toxicity_classes,
            dropout_rate=dropout_rate,
        )
        
        self.intent_head = ClassificationHead(
            input_dim=hidden_size,
            hidden_dim=256,
            num_classes=num_intent_classes,
            dropout_rate=dropout_rate,
        )
        
        # Optionally freeze early BERT layers
        if freeze_bert_layers > 0:
            self._freeze_layers(freeze_bert_layers)
    
    def _freeze_layers(self, num_layers: int):
        """Freeze the first N transformer layers of BERT."""
        # Freeze embeddings
        for param in self.bert.embeddings.parameters():
            param.requires_grad = False
        
        # Freeze first N encoder layers
        for i in range(min(num_layers, len(self.bert.encoder.layer))):
            for param in self.bert.encoder.layer[i].parameters():
                param.requires_grad = False
        
        frozen_params = sum(1 for p in self.bert.parameters() if not p.requires_grad)
        total_params = sum(1 for p in self.bert.parameters())
        print(f"[Model] Froze {frozen_params}/{total_params} BERT parameters")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict:
        """
        Forward pass through the multi-task model.
        
        Args:
            input_ids: Token IDs tensor [batch_size, seq_length].
            attention_mask: Attention mask tensor [batch_size, seq_length].
            
        Returns:
            Dictionary containing:
                - toxicity_logits: Raw logits for toxicity [batch_size, 2]
                - intent_logits: Raw logits for intent [batch_size, 4]
                - toxicity_probs: Softmax probabilities for toxicity
                - intent_probs: Softmax probabilities for intent
        """
        # Get BERT output
        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        
        # Use [CLS] token embedding (first token)
        cls_embedding = bert_output.last_hidden_state[:, 0, :]  # [batch, 768]
        cls_embedding = self.dropout(cls_embedding)
        
        # Pass through both heads
        toxicity_logits = self.toxicity_head(cls_embedding)
        intent_logits = self.intent_head(cls_embedding)
        
        # Compute softmax probabilities
        toxicity_probs = torch.softmax(toxicity_logits, dim=-1)
        intent_probs = torch.softmax(intent_logits, dim=-1)
        
        return {
            "toxicity_logits": toxicity_logits,
            "intent_logits": intent_logits,
            "toxicity_probs": toxicity_probs,
            "intent_probs": intent_probs,
        }
    
    def predict(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict:
        """
        Make predictions (inference mode, no gradients).
        
        Returns:
            Dictionary with predicted labels and probabilities.
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            
            toxicity_pred = torch.argmax(outputs["toxicity_probs"], dim=-1)
            intent_pred = torch.argmax(outputs["intent_probs"], dim=-1)
            
            return {
                "toxicity_pred": toxicity_pred,
                "intent_pred": intent_pred,
                "toxicity_probs": outputs["toxicity_probs"],
                "intent_probs": outputs["intent_probs"],
            }
    
    def get_num_parameters(self) -> dict:
        """Get parameter count breakdown."""
        bert_params = sum(p.numel() for p in self.bert.parameters())
        tox_params = sum(p.numel() for p in self.toxicity_head.parameters())
        intent_params = sum(p.numel() for p in self.intent_head.parameters())
        total = bert_params + tox_params + intent_params
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "bert_backbone": bert_params,
            "toxicity_head": tox_params,
            "intent_head": intent_params,
            "total": total,
            "trainable": trainable,
        }


def load_model(model_path: str, device: torch.device = None) -> MultiTaskHarassmentModel:
    """
    Load a saved model from checkpoint.
    
    Args:
        model_path: Path to the saved model state dict.
        device: Device to load model onto.
        
    Returns:
        Loaded MultiTaskHarassmentModel.
    """
    device = device or DEVICE
    model = MultiTaskHarassmentModel()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

"""
PyTorch Dataset class for the Workplace Harassment Detection System.

Handles tokenization using BERT tokenizer and provides proper
input format for the multi-task model.
"""

import os
import sys
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    BERT_MODEL_NAME, MAX_SEQ_LENGTH,
    TOXICITY_LABEL2ID, INTENT_LABEL2ID,
    TRAIN_SPLIT_PATH, VAL_SPLIT_PATH, TEST_SPLIT_PATH,
    BATCH_SIZE,
)


class HarassmentDataset(Dataset):
    """
    PyTorch Dataset for workplace harassment detection.
    
    Tokenizes text using BERT tokenizer and encodes both
    toxicity and intent labels for multi-task learning.
    
    Args:
        texts: List of text strings.
        toxicity_labels: List of toxicity label strings ('toxic', 'non-toxic').
        intent_labels: List of intent label strings ('harassment', 'sarcasm', etc.).
        tokenizer: HuggingFace tokenizer instance.
        max_length: Maximum sequence length for tokenization.
    """
    
    def __init__(
        self,
        texts: list,
        toxicity_labels: list,
        intent_labels: list,
        tokenizer: BertTokenizer = None,
        max_length: int = MAX_SEQ_LENGTH,
    ):
        self.texts = texts
        self.toxicity_labels = toxicity_labels
        self.intent_labels = intent_labels
        self.max_length = max_length
        
        # Initialize tokenizer
        if tokenizer is None:
            self.tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
        else:
            self.tokenizer = tokenizer
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> dict:
        """
        Get a single tokenized sample with labels.
        
        Returns:
            Dictionary with:
                - input_ids: Token IDs (tensor)
                - attention_mask: Attention mask (tensor)
                - toxicity_label: Encoded toxicity label (tensor)
                - intent_label: Encoded intent label (tensor)
        """
        text = str(self.texts[idx])
        toxicity_label = self.toxicity_labels[idx]
        intent_label = self.intent_labels[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "toxicity_label": torch.tensor(
                TOXICITY_LABEL2ID[toxicity_label], dtype=torch.long
            ),
            "intent_label": torch.tensor(
                INTENT_LABEL2ID[intent_label], dtype=torch.long
            ),
        }


def create_dataloaders(
    train_path: str = None,
    val_path: str = None,
    test_path: str = None,
    batch_size: int = None,
    tokenizer: BertTokenizer = None,
) -> tuple:
    """
    Create PyTorch DataLoaders for train, validation, and test sets.
    
    Args:
        train_path: Path to train split CSV.
        val_path: Path to validation split CSV.
        test_path: Path to test split CSV.
        batch_size: Batch size for DataLoader.
        tokenizer: HuggingFace tokenizer instance.
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_path = train_path or TRAIN_SPLIT_PATH
    val_path = val_path or VAL_SPLIT_PATH
    test_path = test_path or TEST_SPLIT_PATH
    batch_size = batch_size or BATCH_SIZE
    
    if tokenizer is None:
        tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
    
    # Load CSVs
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    # Create datasets
    train_dataset = HarassmentDataset(
        texts=train_df["text"].tolist(),
        toxicity_labels=train_df["toxicity_label"].tolist(),
        intent_labels=train_df["intent_label"].tolist(),
        tokenizer=tokenizer,
    )
    
    val_dataset = HarassmentDataset(
        texts=val_df["text"].tolist(),
        toxicity_labels=val_df["toxicity_label"].tolist(),
        intent_labels=val_df["intent_label"].tolist(),
        tokenizer=tokenizer,
    )
    
    test_dataset = HarassmentDataset(
        texts=test_df["text"].tolist(),
        toxicity_labels=test_df["toxicity_label"].tolist(),
        intent_labels=test_df["intent_label"].tolist(),
        tokenizer=tokenizer,
    )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    
    print(f"[DataLoaders] Created with batch_size={batch_size}")
    print(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_dataset)} samples, {len(val_loader)} batches")
    print(f"  Test:  {len(test_dataset)} samples, {len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader

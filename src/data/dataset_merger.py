"""
Dataset Merger for the Workplace Harassment Detection System.

Merges multiple datasets into a unified schema:
- Jigsaw Toxic Comment Classification (train.csv)
- HateXplain
- Sarcasm News Headlines (from HuggingFace)
- Synthetic workplace data

Produces a single merged CSV with columns: text, toxicity_label, intent_label, source
Applies class balancing to handle the heavy class imbalance in Jigsaw.
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    JIGSAW_TRAIN_PATH, HATEXPLAIN_PATH,
    MERGED_DATASET_PATH, TRAIN_SPLIT_PATH, VAL_SPLIT_PATH, TEST_SPLIT_PATH,
    SYNTHETIC_DATA_PATH, PROCESSED_DATA_DIR,
    MAX_NONTOXIC_JIGSAW_SAMPLES, SARCASM_DATASET_NAME, RANDOM_SEED,
)
from data.preprocessing import preprocess_text


def load_jigsaw(path: str, max_nontoxic: int = None) -> pd.DataFrame:
    """
    Load and transform Jigsaw Toxic Comment dataset.
    
    Mapping:
        - Any toxic flag = 1 -> toxicity_label='toxic', intent_label='harassment'
        - All flags = 0 -> toxicity_label='non-toxic', intent_label='neutral'
    
    Args:
        path: Path to jigsaw_train.csv
        max_nontoxic: Maximum non-toxic samples to keep (for balancing).
        
    Returns:
        DataFrame with unified schema.
    """
    print(f"[Dataset Merger] Loading Jigsaw from: {path}")
    df = pd.read_csv(path)
    
    # Create binary toxic label: 1 if any toxicity flag is set
    toxic_cols = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    df["is_toxic"] = (df[toxic_cols].sum(axis=1) > 0).astype(int)
    
    # Map to unified labels
    df["toxicity_label"] = df["is_toxic"].map({1: "toxic", 0: "non-toxic"})
    df["intent_label"] = df["is_toxic"].map({1: "harassment", 0: "neutral"})
    df["text"] = df["comment_text"]
    df["source"] = "jigsaw"
    
    # Balance: subsample non-toxic class
    toxic_df = df[df["toxicity_label"] == "toxic"]
    nontoxic_df = df[df["toxicity_label"] == "non-toxic"]
    
    if max_nontoxic and len(nontoxic_df) > max_nontoxic:
        nontoxic_df = nontoxic_df.sample(n=max_nontoxic, random_state=RANDOM_SEED)
        print(f"  Subsampled non-toxic Jigsaw: {len(nontoxic_df)} (from {len(df[df['toxicity_label'] == 'non-toxic'])})")
    
    result = pd.concat([toxic_df, nontoxic_df], ignore_index=True)
    result = result[["text", "toxicity_label", "intent_label", "source"]]
    
    print(f"  Jigsaw loaded: {len(result)} samples (toxic: {len(toxic_df)}, non-toxic: {len(nontoxic_df)})")
    return result


def load_hatexplain(path: str) -> pd.DataFrame:
    """
    Load and transform HateXplain dataset.
    
    Mapping:
        - hatespeech -> toxic, harassment
        - offensive -> toxic, harassment
        - normal -> non-toxic, neutral
    
    Args:
        path: Path to hatexplain.csv
        
    Returns:
        DataFrame with unified schema.
    """
    print(f"[Dataset Merger] Loading HateXplain from: {path}")
    df = pd.read_csv(path)
    
    # Map labels
    toxicity_map = {"hatespeech": "toxic", "offensive": "toxic", "normal": "non-toxic"}
    intent_map = {"hatespeech": "harassment", "offensive": "harassment", "normal": "neutral"}
    
    df["toxicity_label"] = df["label"].map(toxicity_map)
    df["intent_label"] = df["label"].map(intent_map)
    df["source"] = "hatexplain"
    
    # Keep only valid rows
    df = df.dropna(subset=["text", "toxicity_label", "intent_label"])
    result = df[["text", "toxicity_label", "intent_label", "source"]]
    
    print(f"  HateXplain loaded: {len(result)} samples")
    print(f"    hatespeech: {len(df[df['label'] == 'hatespeech'])}")
    print(f"    offensive: {len(df[df['label'] == 'offensive'])}")
    print(f"    normal: {len(df[df['label'] == 'normal'])}")
    return result


def load_sarcasm_dataset() -> pd.DataFrame:
    """
    Load Sarcasm News Headlines dataset from HuggingFace.
    
    Mapping:
        - is_sarcastic = 1 -> toxic, sarcasm
        - is_sarcastic = 0 -> non-toxic, neutral
    
    Returns:
        DataFrame with unified schema.
    """
    print(f"[Dataset Merger] Loading Sarcasm dataset from HuggingFace: {SARCASM_DATASET_NAME}")
    
    try:
        from datasets import load_dataset
        dataset = load_dataset(SARCASM_DATASET_NAME, split="train")
        df = dataset.to_pandas()
    except Exception as e:
        print(f"  WARNING: Could not load sarcasm dataset from HuggingFace: {e}")
        print("  Attempting to load from alternative source...")
        
        try:
            # Fallback: try loading from a local JSON if available
            alt_name = "newsheadlines"
            dataset = load_dataset("json", data_files="data/raw/sarcasm.json", split="train")
            df = dataset.to_pandas()
        except Exception:
            print("  WARNING: Sarcasm dataset not available. Proceeding without it.")
            return pd.DataFrame(columns=["text", "toxicity_label", "intent_label", "source"])
    
    # Identify columns (different dataset versions have different column names)
    text_col = None
    label_col = None
    
    for col in ["headline", "text", "sentence", "article_link"]:
        if col in df.columns:
            text_col = col
            break
    
    for col in ["is_sarcastic", "label", "sarcastic"]:
        if col in df.columns:
            label_col = col
            break
    
    if text_col is None or label_col is None:
        print(f"  WARNING: Could not identify columns in sarcasm dataset. Columns: {df.columns.tolist()}")
        return pd.DataFrame(columns=["text", "toxicity_label", "intent_label", "source"])
    
    df["text"] = df[text_col]
    df["toxicity_label"] = df[label_col].map({1: "toxic", 0: "non-toxic"})
    df["intent_label"] = df[label_col].map({1: "sarcasm", 0: "neutral"})
    df["source"] = "sarcasm_headlines"
    
    # Take a balanced subset (too many sarcasm examples would dominate)
    sarcastic = df[df["toxicity_label"] == "toxic"]
    nonsarcastic = df[df["toxicity_label"] == "non-toxic"]
    
    # Limit to 5000 sarcastic + 5000 non-sarcastic
    max_per_class = 5000
    if len(sarcastic) > max_per_class:
        sarcastic = sarcastic.sample(n=max_per_class, random_state=RANDOM_SEED)
    if len(nonsarcastic) > max_per_class:
        nonsarcastic = nonsarcastic.sample(n=max_per_class, random_state=RANDOM_SEED)
    
    result = pd.concat([sarcastic, nonsarcastic], ignore_index=True)
    result = result[["text", "toxicity_label", "intent_label", "source"]]
    
    print(f"  Sarcasm loaded: {len(result)} samples (sarcastic: {len(sarcastic)}, non-sarcastic: {len(nonsarcastic)})")
    return result


def load_synthetic(path: str) -> pd.DataFrame:
    """
    Load synthetic workplace data.
    
    Args:
        path: Path to synthetic_workplace.csv
        
    Returns:
        DataFrame with unified schema.
    """
    if not os.path.exists(path):
        print(f"[Dataset Merger] Synthetic data not found at {path}. Generating...")
        from data.synthetic_generator import generate_synthetic_data
        return generate_synthetic_data(path)
    
    print(f"[Dataset Merger] Loading synthetic data from: {path}")
    df = pd.read_csv(path)
    print(f"  Synthetic loaded: {len(df)} samples")
    return df


def merge_datasets(
    jigsaw_path: str = None,
    hatexplain_path: str = None,
    synthetic_path: str = None,
    output_path: str = None,
    apply_preprocessing: bool = True,
) -> pd.DataFrame:
    """
    Merge all datasets into a single unified dataset.
    
    Pipeline:
        1. Load each dataset with label mappings
        2. Concatenate all
        3. Apply text preprocessing
        4. Remove duplicates and empty texts
        5. Create stratified train/val/test splits
        6. Save all files
    
    Args:
        jigsaw_path: Path to Jigsaw train CSV.
        hatexplain_path: Path to HateXplain CSV.
        synthetic_path: Path to synthetic CSV.
        output_path: Path to save merged dataset.
        apply_preprocessing: Whether to apply text preprocessing.
        
    Returns:
        Merged DataFrame.
    """
    jigsaw_path = jigsaw_path or JIGSAW_TRAIN_PATH
    hatexplain_path = hatexplain_path or HATEXPLAIN_PATH
    synthetic_path = synthetic_path or SYNTHETIC_DATA_PATH
    output_path = output_path or MERGED_DATASET_PATH
    
    print("=" * 70)
    print("DATASET MERGER - Workplace Harassment Detection")
    print("=" * 70)
    
    # Load all datasets
    dfs = []
    
    # 1. Jigsaw (with balancing)
    if os.path.exists(jigsaw_path):
        jigsaw_df = load_jigsaw(jigsaw_path, max_nontoxic=MAX_NONTOXIC_JIGSAW_SAMPLES)
        dfs.append(jigsaw_df)
    else:
        print(f"  WARNING: Jigsaw dataset not found at {jigsaw_path}")
    
    # 2. HateXplain
    if os.path.exists(hatexplain_path):
        hatexplain_df = load_hatexplain(hatexplain_path)
        dfs.append(hatexplain_df)
    else:
        print(f"  WARNING: HateXplain dataset not found at {hatexplain_path}")
    
    # 3. Sarcasm (from HuggingFace)
    sarcasm_df = load_sarcasm_dataset()
    if len(sarcasm_df) > 0:
        dfs.append(sarcasm_df)
    
    # 4. Synthetic
    synthetic_df = load_synthetic(synthetic_path)
    if len(synthetic_df) > 0:
        dfs.append(synthetic_df)
    
    # Merge all
    if len(dfs) == 0:
        raise ValueError("No datasets were loaded! Check file paths.")
    
    merged = pd.concat(dfs, ignore_index=True)
    print(f"\n[Dataset Merger] Total merged samples: {len(merged)}")
    
    # Apply preprocessing
    if apply_preprocessing:
        print("[Dataset Merger] Applying text preprocessing...")
        merged["text"] = merged["text"].apply(preprocess_text)
    
    # Remove empty/null texts
    merged = merged.dropna(subset=["text"])
    merged = merged[merged["text"].str.len() > 0]
    
    # Remove duplicates
    before_dedup = len(merged)
    merged = merged.drop_duplicates(subset=["text"], keep="first")
    print(f"[Dataset Merger] Removed {before_dedup - len(merged)} duplicates")
    
    # Shuffle
    merged = merged.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    
    # Print final statistics
    print(f"\n{'=' * 50}")
    print(f"FINAL DATASET STATISTICS")
    print(f"{'=' * 50}")
    print(f"Total samples: {len(merged)}")
    print(f"\nToxicity distribution:")
    print(merged["toxicity_label"].value_counts().to_string())
    print(f"\nIntent distribution:")
    print(merged["intent_label"].value_counts().to_string())
    print(f"\nSource distribution:")
    print(merged["source"].value_counts().to_string())
    
    # Save merged dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    merged.to_csv(output_path, index=False)
    print(f"\n[Dataset Merger] Saved merged dataset to: {output_path}")
    
    # Create stratified train/val/test splits
    create_splits(merged)
    
    return merged


def create_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple:
    """
    Create stratified train/val/test splits.
    
    Stratification is done on a combined label to ensure both
    toxicity and intent distributions are preserved.
    
    Args:
        df: Merged dataset DataFrame.
        train_ratio: Fraction for training set.
        val_ratio: Fraction for validation set.
        test_ratio: Fraction for test set.
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    print(f"\n[Dataset Merger] Creating splits: {train_ratio}/{val_ratio}/{test_ratio}")
    
    # Create combined stratification label
    df["strat_label"] = df["toxicity_label"] + "_" + df["intent_label"]
    
    # First split: train vs (val + test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=df["strat_label"],
        random_state=RANDOM_SEED,
    )
    
    # Second split: val vs test
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["strat_label"],
        random_state=RANDOM_SEED,
    )
    
    # Drop the stratification column
    train_df = train_df.drop(columns=["strat_label"])
    val_df = val_df.drop(columns=["strat_label"])
    test_df = test_df.drop(columns=["strat_label"])
    
    # Save splits
    train_df.to_csv(TRAIN_SPLIT_PATH, index=False)
    val_df.to_csv(VAL_SPLIT_PATH, index=False)
    test_df.to_csv(TEST_SPLIT_PATH, index=False)
    
    print(f"  Train: {len(train_df)} samples -> {TRAIN_SPLIT_PATH}")
    print(f"  Val:   {len(val_df)} samples -> {VAL_SPLIT_PATH}")
    print(f"  Test:  {len(test_df)} samples -> {TEST_SPLIT_PATH}")
    
    return train_df, val_df, test_df


if __name__ == "__main__":
    merge_datasets()

# 🛡️ Workplace Harassment Detection using BERT

A production-quality, multi-task BERT-based NLP system for detecting workplace harassment in professional communications (chats, emails, messaging platforms).

## 🎯 Features

- **Toxicity Detection**: Binary classification (toxic / non-toxic)
- **Intent Classification**: 4-class classification (harassment, sarcasm, passive_aggressive, neutral)
- **Emoji-Aware Analysis**: Converts emojis to text for semantic understanding
- **Combined Scoring Engine**: Weighted score (0.6 × toxicity + 0.4 × intent risk)
- **Threshold Decision Engine**: Allow / Warn / Block based on score
- **Professional Rewrite**: Flan-T5 powered message rewriter for flagged messages
- **SHAP Explainability**: Token-level explanations highlighting harassment indicators
- **Streamlit Web App**: Interactive dark-themed UI for real-time analysis

## 🏗️ Architecture

```
Input → Preprocessing → BERT (shared backbone) → [CLS] embedding
                                                      ├── Toxicity Head → 2 classes
                                                      └── Intent Head → 4 classes
                                                                ↓
                                            Combined Score → Threshold → Decision
                                                                ↓
                                                     SHAP Explanation + Flan-T5 Rewrite
```

## 📁 Project Structure

```
├── data/
│   ├── raw/              # Original CSV datasets
│   ├── processed/        # Merged & split datasets
│   └── synthetic/        # Generated workplace examples
├── src/
│   ├── config.py         # All hyperparameters & paths
│   ├── data/             # Data pipeline (preprocessing, merging, dataset)
│   ├── models/           # Multi-task BERT model & trainer
│   ├── engine/           # Scoring & threshold engine
│   ├── suggestion/       # Flan-T5 message rewriter
│   ├── explainability/   # SHAP explainer
│   └── utils/            # Evaluation metrics
├── models/               # Saved checkpoints
├── train.py              # Main training script
├── evaluate.py           # Evaluation script
├── app.py                # Streamlit application
└── requirements.txt      # Dependencies
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train.py
```

### 3. Evaluate
```bash
python evaluate.py
```

### 4. Launch the App
```bash
streamlit run app.py
```

## 📊 Datasets

| Dataset | Samples | Purpose |
|---------|---------|---------|
| Jigsaw Toxic Comments | ~46,000 (balanced) | Toxicity detection |
| HateXplain | ~20,000 | Hate speech + offensive language |
| Sarcasm News Headlines | ~10,000 | Sarcasm intent |
| Synthetic Workplace | ~250 | Passive aggression, emoji harassment |

## 🎛️ Hyperparameters

| Parameter | Value |
|-----------|-------|
| Model | bert-base-uncased |
| Max Seq Length | 128 |
| Batch Size | 16 |
| Learning Rate | 2e-5 |
| Epochs | 4 |
| Dropout | 0.3 |

## 📈 Target Metrics

| Metric | Toxicity | Intent |
|--------|----------|--------|
| F1 Score | ≥ 0.85 | ≥ 0.80 |
| Accuracy | ≥ 0.87 | ≥ 0.82 |

## 🛠️ Technology Stack

- **PyTorch** + **HuggingFace Transformers** — Model training
- **BERT** (bert-base-uncased) — Text encoding
- **Flan-T5** (google/flan-t5-base) — Message rewriting
- **SHAP** — Explainability
- **Streamlit** — Web interface
- **scikit-learn** — Metrics & evaluation

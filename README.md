# 🛡️ Context-Aware Workplace Harassment Detection with Explainable AI and Intelligent Message Rewriting

A production-quality, research-driven NLP system for detecting workplace harassment in professional communications. The system combines a fine-tuned multi-task BERT model with a **Tri-Model Evolution Architecture** for message rewriting, SHAP-based token-level explainability, and a comprehensive analytics suite — all served through an interactive Streamlit web application.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔍 **Toxicity Detection** | Binary classification (toxic / non-toxic) using fine-tuned BERT |
| 🎯 **Intent Classification** | 4-class intent detection: `harassment`, `sarcasm`, `passive_aggressive`, `neutral` |
| 🧮 **Combined Scoring Engine** | Weighted composite score: `0.6 × toxicity + 0.4 × intent_risk` |
| 🚦 **Threshold Decision Engine** | Three-tier decisions: **ALLOW** / **WARN** / **BLOCK** |
| 🔁 **Intelligent Message Rewriting** | Phi-3 Mini (via Ollama) rewrites flagged messages into professional workplace language |
| 🔬 **Explainable AI (SHAP)** | Gradient × Input attribution to highlight toxic tokens |
| 😀 **Emoji-Aware Analysis** | Converts emoji to semantically meaningful text before analysis |
| 📊 **Model Analytics Dashboard** | In-app energy benchmarking, model comparison, and 8-chart evolution report |
| 🧪 **Statistical Baseline Comparison** | McNemar's test comparing BERT vs. TF-IDF+LR vs. DistilBERT |
| ⚡ **Energy Benchmarking** | CPU/RAM profiling, latency measurement, and CO₂ emission estimates |

---

## 🏗️ Architecture Overview

```
Input Text
    │
    ▼
Preprocessing (emoji → text, lowercasing, cleaning)
    │
    ▼
BERT Tokenizer (bert-base-uncased, max_len=128)
    │
    ▼
Multi-Task BERT Backbone
    ├── [CLS] → Toxicity Head → 2 classes (non-toxic / toxic)
    └── [CLS] → Intent Head   → 4 classes (neutral / harassment / sarcasm / passive_aggressive)
    │
    ▼
Combined Scoring Engine
    │  score = 0.6 × toxicity_prob + 0.4 × intent_risk_score
    ▼
Threshold Engine
    │  < 0.30     → ✅ ALLOW
    │  0.30–0.60  → ⚠️  WARN
    │  > 0.60     → 🚫 BLOCK
    │
    ├── SHAP Explainer (Gradient × Input token attribution)
    │
    └── Message Rewriter (Phi-3 Mini via Ollama)
            └── Fallback: Flan-T5-Large (google/flan-t5-large)
```

---

## 🔁 Tri-Model Evolution Architecture (Message Rewriting)

The rewriting pipeline demonstrates a **research-driven model evolution** across three phases:

| Phase | Model | Role | Key Limitation |
|---|---|---|---|
| **Phase 1** | T5 Paraphraser (`humarin/chatgpt_paraphraser_on_T5_base`) | General paraphrasing baseline | Semantic drift; retains passive-aggression |
| **Phase 2** | ParaDetox (`s-nlp/bart-base-detox`) | Specialized detoxification | Non-toxic but not professionally framed |
| **Phase 3 ✅** | Phi-3 Mini (via Ollama — **Production**) | Professional workplace rewriting | Requires local Ollama instance |

Run `evaluate_rewriter.py` to reproduce the full benchmarking comparison with 8 charts and an auto-generated migration report.

---

## 📁 Project Structure

```
Workplace Harassment/
│
├── app.py                         # 🖥️  Main Streamlit web application
├── styles.py                      # 🎨  Dark-themed CSS styles for Streamlit
├── ui_components.py               # 🧩  Reusable HTML/SVG UI widgets
│
├── train.py                       # 🏋️  Model training pipeline
├── evaluate.py                    # 📋  Standard evaluation (accuracy, F1)
├── evaluate_rewriter.py           # 📊  Tri-model benchmarking + 8 charts + migration report
├── model_comparison.py            # 🔬  BERT vs. TF-IDF+LR vs. DistilBERT (McNemar's test)
├── energy_benchmark.py            # ⚡  CPU/RAM energy & latency benchmarking
│
├── src/
│   ├── config.py                  # ⚙️  All hyperparameters, paths & constants
│   ├── toxicity_detector.py       # 🔍  High-level toxicity detection facade
│   │
│   ├── data/
│   │   ├── preprocessing.py       # 🧹  Text cleaning, emoji handling
│   │   ├── merging.py             # 🔀  Dataset merging logic
│   │   └── dataset.py             # 📦  PyTorch Dataset + DataLoader factory
│   │
│   ├── models/
│   │   ├── harassment_model.py    # 🤖  MultiTaskHarassmentModel (BERT backbone + 2 heads)
│   │   └── trainer.py             # 🏃  Training loop with early stopping & LR scheduling
│   │
│   ├── engine/
│   │   ├── scoring.py             # 🧮  Composite score computation
│   │   └── threshold_engine.py    # 🚦  ALLOW/WARN/BLOCK decision logic
│   │
│   ├── suggestion/
│   │   ├── rewriter.py            # 📝  T5Rewriter + DetoxRewriter (legacy benchmarking)
│   │   ├── professional_feedback_generator.py  # 🤝  Phi-3 via Ollama (production)
│   │   └── evaluator.py           # 📐  PipelineEvaluator (all rewrite metrics)
│   │
│   ├── explainability/
│   │   └── shap_explainer.py      # 🔬  Gradient×Input token attribution (SHAP-style)
│   │
│   └── utils/                     # 🛠️  Shared utilities
│
├── data/
│   ├── raw/                       # Original CSV datasets
│   ├── processed/                 # Merged + train/val/test splits
│   └── synthetic/                 # Synthetic workplace examples
│
├── models/
│   └── best_model/
│       └── best_model.pt          # 💾  Saved fine-tuned BERT checkpoint
│
├── docs/
│   └── professionalism_score.md   # 📖  Detailed scoring methodology documentation
│
├── chart_1_toxicity.png           # 📈  Toxicity reduction comparison chart
├── chart_2_similarity.png         # 📈  Semantic similarity comparison chart
├── chart_3_professionalism.png    # 📈  Professionalism score comparison chart
├── chart_4_readability.png        # 📈  Readability comparison chart
├── chart_5_latency.png            # 📈  Inference latency comparison chart
├── chart_6_cpu.png                # 📈  CPU usage comparison chart
├── chart_7_memory.png             # 📈  Memory delta comparison chart
├── chart_8_radar.png              # 📈  Radar chart (all 4 metrics combined)
│
└── requirements.txt               # 📦  Python dependencies
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Datasets

Place the following files in `data/raw/`:
- `jigsaw_train.csv` — Jigsaw Toxic Comments
- `jigsaw_test.csv`
- `hatexplain.csv` — HateXplain dataset

### 3. Train the Model

```bash
python train.py
```

The best checkpoint is saved automatically to `models/best_model/best_model.pt`.

### 4. Evaluate Classification Performance

```bash
python evaluate.py
```

### 5. Launch the Streamlit App

```bash
streamlit run app.py
```

### 6. (Optional) Set Up Phi-3 via Ollama for Message Rewriting

```bash
# Install Ollama from https://ollama.com
ollama pull phi3:mini
ollama serve
```

The app will automatically connect to Ollama at `http://localhost:11434`.

---

## 📊 Benchmark Scripts

### Model Comparison (BERT vs. Baselines)

Compares fine-tuned BERT against TF-IDF + Logistic Regression and DistilBERT + LR using bootstrap confidence intervals and McNemar's statistical significance test:

```bash
python model_comparison.py
```

### Rewriter Evolution Benchmark

Evaluates all three rewriting models (T5, ParaDetox, Phi-3) across 7 metrics and generates 8 comparison charts plus a migration report:

```bash
python evaluate_rewriter.py
```

Outputs: `chart_1_toxicity.png` through `chart_8_radar.png` + `Why We Migrated Models.md`

### Energy & Performance Benchmark

Measures model size, inference latency (per-sample and burst), CPU utilization, throughput, and estimates training/inference energy consumption and CO₂ impact:

```bash
python energy_benchmark.py
```

---

## 📐 Professionalism Score

The `PipelineEvaluator` computes a custom **Professionalism Score (0–1)** using a 4-component weighted heuristic:

| Component | Weight | Logic |
|---|---|---|
| Formal Vocabulary Ratio | **+0.40** | Presence of constructive words (collaborate, align, review, ...) |
| Absence of Informal/Toxic Vocabulary | **+0.30** | Penalizes slang and toxicity (idiot, stupid, trash, ...) |
| Absence of Personal Attacks | **+0.20** | Regex detection of directed hostility |
| Structural Quality | **+0.10** | Proper capitalization + sentence-ending punctuation |

See [`docs/professionalism_score.md`](docs/professionalism_score.md) for full methodology and worked examples.

---

## 📦 Datasets

| Dataset | Approx. Samples | Purpose |
|---|---|---|
| Jigsaw Toxic Comments | ~46,000 (balanced) | Binary toxicity detection |
| HateXplain | ~20,000 | Hate speech & offensive language |
| Sarcasm News Headlines | ~10,000 | Sarcasm intent classification |
| Synthetic Workplace | ~250 | Passive aggression, emoji harassment |

---

## ⚙️ Hyperparameters

| Parameter | Value |
|---|---|
| Base Model | bert-base-uncased |
| Max Sequence Length | 128 |
| Batch Size | 16 |
| Learning Rate | 2e-5 |
| Epochs | 4 (early stopping, patience=2) |
| Dropout | 0.3 |
| Weight Decay | 0.01 |
| Warmup Ratio | 0.1 |
| Toxicity Weight (scoring) | 0.6 |
| Intent Weight (scoring) | 0.4 |
| ALLOW Threshold | < 0.30 |
| WARN Threshold | 0.30 – 0.60 |
| BLOCK Threshold | > 0.60 |

---

## 🎛️ Intent Risk Mapping

| Intent | Risk Score |
|---|---|
| neutral | 0.0 |
| sarcasm | 0.5 |
| passive_aggressive | 0.7 |
| harassment | 1.0 |

**Final Score Formula:**

```
final_score = 0.6 × P(toxic) + 0.4 × intent_risk_score
```

---

## 🔬 Explainability (SHAP-Style)

The `SHAPExplainer` uses the **Gradient × Input** attribution method:

```
importance(token_i) = || ∇(output) · embedding_i ||₂
```

- Uses forward hooks to capture per-position embedding gradients
- WordPiece tokens are merged for clean word-level display
- Special tokens ([PAD], [CLS], [SEP]) are excluded from output
- Rendered as color-coded token chips in the Streamlit UI:
  - 🔴 Red — toxic contribution
  - 🟢 Green — safe contribution
  - ⚫ Grey — neutral

---

## 🛠️ Technology Stack

| Category | Library / Tool |
|---|---|
| Deep Learning | PyTorch ≥ 2.0 |
| Transformers | HuggingFace Transformers ≥ 4.35 |
| Detection Model | BERT (bert-base-uncased) |
| Rewriting (Benchmarking) | T5 Paraphraser, ParaDetox (BART) |
| Rewriting (Production) | Phi-3 Mini via Ollama |
| Explainability | Gradient × Input (SHAP-inspired, custom) |
| Web UI | Streamlit ≥ 1.28 |
| Visualization | Matplotlib, Seaborn, Plotly |
| Statistical Testing | scikit-learn, SciPy (McNemar's test, bootstrap CI) |
| Text Metrics | textstat, emoji |
| Hardware Profiling | psutil |

---

## 📈 Target Performance Metrics

| Metric | Toxicity Task | Intent Task |
|---|---|---|
| F1 Score | ≥ 0.85 | ≥ 0.80 |
| Accuracy | ≥ 0.87 | ≥ 0.82 |

---

## 🗺️ Roadmap

- [ ] GPU-accelerated training and inference support
- [ ] Real-time REST API endpoint (FastAPI)
- [ ] Multi-language support (multilingual BERT)
- [ ] Feedback loop for continuous model retraining from user corrections
- [ ] Larger synthetic workplace corpus for data augmentation

---

## 📄 License

This project is developed for academic research purposes.

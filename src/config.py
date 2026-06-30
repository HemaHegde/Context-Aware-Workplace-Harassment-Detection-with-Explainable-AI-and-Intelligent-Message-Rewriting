"""
Centralized configuration for the Workplace Harassment Detection System.
All hyperparameters, paths, and constants are defined here.
"""

import os
import torch

# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
SYNTHETIC_DATA_DIR = os.path.join(DATA_DIR, "synthetic")
MODEL_DIR = os.path.join(BASE_DIR, "models", "best_model")

# Raw dataset paths
JIGSAW_TRAIN_PATH = os.path.join(RAW_DATA_DIR, "jigsaw_train.csv")
JIGSAW_TEST_PATH = os.path.join(RAW_DATA_DIR, "jigsaw_test.csv")
HATEXPLAIN_PATH = os.path.join(RAW_DATA_DIR, "hatexplain.csv")

# Processed dataset paths
MERGED_DATASET_PATH = os.path.join(PROCESSED_DATA_DIR, "merged_dataset.csv")
TRAIN_SPLIT_PATH = os.path.join(PROCESSED_DATA_DIR, "train_split.csv")
VAL_SPLIT_PATH = os.path.join(PROCESSED_DATA_DIR, "val_split.csv")
TEST_SPLIT_PATH = os.path.join(PROCESSED_DATA_DIR, "test_split.csv")

# Synthetic data path
SYNTHETIC_DATA_PATH = os.path.join(SYNTHETIC_DATA_DIR, "synthetic_workplace.csv")

# ============================================================
# MODEL CONFIGURATION
# ============================================================
BERT_MODEL_NAME = "bert-base-uncased"
T5_PARAPHRASER_MODEL_NAME = "humarin/chatgpt_paraphraser_on_T5_base"
PARADETOX_MODEL_NAME = "s-nlp/bart-base-detox"

# Ollama Phi-3 Configuration (Primary Production Model)
OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "phi3:mini"

# Stage 2 professional rewriter (Flan-T5-Large for better reasoning)
PROFESSIONAL_REWRITER_MODEL_NAME = "google/flan-t5-large"

# ============================================================
# TOKENIZER SETTINGS
# ============================================================
MAX_SEQ_LENGTH = 128

# ============================================================
# TRAINING HYPERPARAMETERS
# ============================================================
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 4
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
DROPOUT_RATE = 0.3
EARLY_STOPPING_PATIENCE = 2
GRADIENT_ACCUMULATION_STEPS = 1

# ============================================================
# TASK LABELS
# ============================================================
TOXICITY_LABELS = ["non-toxic", "toxic"]
INTENT_LABELS = ["neutral", "harassment", "sarcasm", "passive_aggressive"]

NUM_TOXICITY_CLASSES = len(TOXICITY_LABELS)
NUM_INTENT_CLASSES = len(INTENT_LABELS)

# Label-to-index mappings
TOXICITY_LABEL2ID = {label: idx for idx, label in enumerate(TOXICITY_LABELS)}
TOXICITY_ID2LABEL = {idx: label for idx, label in enumerate(TOXICITY_LABELS)}

INTENT_LABEL2ID = {label: idx for idx, label in enumerate(INTENT_LABELS)}
INTENT_ID2LABEL = {idx: label for idx, label in enumerate(INTENT_LABELS)}

# ============================================================
# SCORING ENGINE
# ============================================================
TOXICITY_WEIGHT = 0.6
INTENT_WEIGHT = 0.4

# Intent risk scores (how risky each intent is)
INTENT_RISK_SCORES = {
    "neutral": 0.0,
    "sarcasm": 0.5,
    "passive_aggressive": 0.7,
    "harassment": 1.0,
}

# ============================================================
# THRESHOLD ENGINE
# ============================================================
ALLOW_THRESHOLD = 0.3      # score < 0.3 → ALLOW
WARN_THRESHOLD = 0.6       # 0.3 <= score <= 0.6 → WARN
                            # score > 0.6 → BLOCK
PHI3_TOXICITY_THRESHOLD = 0.3  # Threshold above which Phi-3 rewriting is triggered

# ============================================================
# DATASET BALANCING
# ============================================================
MAX_NONTOXIC_JIGSAW_SAMPLES = 30000   # Subsample majority class
SARCASM_DATASET_NAME = "raquiba/Sarcasm_News_Headline"

# ============================================================
# DEVICE
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# SUGGESTION ENGINE
# ============================================================
REWRITE_PROMPT_TEMPLATE = (
    "Rewrite the following rude or hostile workplace message into a polite, professional version. "
    "Keep the same topic and intent but remove hostility, sarcasm, and insults.\n\n"
    "Rude: You are an absolute idiot and this report is trash.\n"
    "Professional: This report needs significant revision. Let's work on improving it together.\n\n"
    "Rude: Why is this taking so long? You're so slow and incompetent.\n"
    "Professional: Could you provide an update on the progress? Let me know if there are any blockers I can help with.\n\n"
    "Rude: Per my last email, I already explained this. Not sure how else to help you understand.\n"
    "Professional: I wanted to follow up on my previous email. Let me know if you'd like to discuss this further.\n\n"
    "Rude: Oh wonderful, another meeting that could have been an email.\n"
    "Professional: I have some concerns about our current meeting schedule. Could we evaluate which discussions need a live sync?\n\n"
    "Rude: I'm surprised you got promoted honestly. Some people just get lucky I guess.\n"
    "Professional: Congratulations on your promotion. I look forward to seeing the contributions you'll make in your new role.\n\n"
    "Rude: {message}\n"
    "Professional:"
)
REWRITE_MAX_LENGTH = 150
REWRITE_TEMPERATURE = 0.3

# ============================================================
# OLLAMA PROFESSIONAL FEEDBACK REWRITER (PHI-3)
# ============================================================
OLLAMA_PROMPT_TEMPLATE = (
    "You are a workplace communication assistant.\n"
    "Your task is to rewrite workplace messages into professional, respectful, and constructive feedback.\n\n"
    "Rules:\n"
    "* Return ONLY the rewritten message.\n"
    "* Do NOT write emails.\n"
    "* Do NOT add greetings.\n"
    "* Do NOT add introductions.\n"
    "* Do NOT add sign-offs.\n"
    "* Do NOT use phrases such as:\n"
    "  * Dear ...\n"
    "  * Hello ...\n"
    "  * Warm Regards\n"
    "  * Kind Regards\n"
    "  * Sincerely\n"
    "  * Thank you for your understanding\n"
    "* Do NOT create placeholders like [Name], [Recipient], [Manager], etc.\n"
    "* Do NOT explain why the message is toxic.\n"
    "* Do NOT analyze the message.\n"
    "* Do NOT describe the rewrite.\n"
    "* Keep the output concise.\n"
    "* Maximum 2 sentences.\n"
    "* Preserve the original intent and criticism.\n"
    "* Remove sarcasm, insults, aggression, and toxic language.\n"
    "* Focus on work quality, communication, behavior, outcomes, or processes.\n"
    "* Make the output suitable for workplace communication.\n\n"
    "Message:\n{input_text}\n\n"
    "Expected Examples:\n\n"
    "Input:\n"
    "\"wow you finally replied after three days\"\n\n"
    "Output:\n"
    "\"Thank you for getting back to me. More timely responses would help maintain smoother communication and project progress.\"\n\n"
    "Input:\n"
    "\"You are an absolute idiot and this report is trash.\"\n\n"
    "Output:\n"
    "\"The report does not meet the expected quality standards and would benefit from additional revisions and improvements.\"\n\n"
    "Input:\n"
    "\"Stop wasting everyone's time with these stupid ideas.\"\n\n"
    "Output:\n"
    "\"I believe these ideas require further evaluation before moving forward to ensure they effectively address the team's objectives.\"\n\n"
    "Input:\n"
    "\"you are such a fat employee\"\n\n"
    "Output:\n"
    "\"It would be more constructive to focus on work performance and professional responsibilities.\"\n\n"
    "Output:\n"
)
OLLAMA_TEMPERATURE = 0.2
OLLAMA_TOP_P = 0.9
OLLAMA_NUM_PREDICT = 80


# ============================================================
# RANDOM SEED
# ============================================================
RANDOM_SEED = 42

# ============================================================
# LOGGING
# ============================================================
LOG_INTERVAL = 50   # Log every N batches during training

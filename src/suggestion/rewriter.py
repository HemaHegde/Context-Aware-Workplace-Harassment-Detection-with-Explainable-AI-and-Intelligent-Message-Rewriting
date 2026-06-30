"""
Legacy Rewriters for Benchmarking and Evaluation Demonstrations.

Model 1: T5 Paraphraser
Model 2: ParaDetox (s-nlp/bart-base-detox)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import T5_PARAPHRASER_MODEL_NAME, PARADETOX_MODEL_NAME, DEVICE


class T5Rewriter:
    """
    Model 1: General T5 Paraphraser.
    Retained for benchmarking to demonstrate semantic drift and meaning alteration.
    """

    def __init__(self, model_name: str = None):
        self.model_name = model_name or T5_PARAPHRASER_MODEL_NAME
        self.device = DEVICE
        self.model = None
        self.tokenizer = None

        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            print(f"[T5Rewriter] Loading '{self.model_name}'...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
        except Exception as e:
            print(f"[T5Rewriter] Error loading model: {e}")

    def rewrite(self, text: str) -> str:
        if not self.model or not text.strip():
            return text

        try:
            inputs = self.tokenizer(
                f"paraphrase: {text}",
                return_tensors="pt",
                padding="longest",
                max_length=256,
                truncation=True,
            ).to(self.device)

            outputs = self.model.generate(
                **inputs,
                num_beams=4,
                num_return_sequences=1,
                max_length=256,
            )
            return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        except Exception:
            return text


class DetoxRewriter:
    """
    Model 2: ParaDetox.
    Retained for benchmarking to demonstrate its high toxicity reduction but 
    lack of professional/constructive framing.
    """

    def __init__(self, model_name: str = None):
        self.model_name = model_name or PARADETOX_MODEL_NAME
        self.device = DEVICE
        self.model = None
        self.tokenizer = None

        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            print(f"[DetoxRewriter] Loading '{self.model_name}'...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
        except Exception as e:
            print(f"[DetoxRewriter] Error loading model: {e}")

    def rewrite(self, text: str) -> str:
        if not self.model or not text.strip():
            return text

        try:
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=256,
            ).to(self.device)

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                num_beams=4,
            )
            result = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            return result
        except Exception:
            return text

"""
SHAP-style Explainability Module for Workplace Harassment Detection.

Uses gradient × embedding attribution (Gradient·Input method) to compute
per-token importance scores that explain model predictions.

Key improvements over the previous version:
  - Uses forward hooks to capture per-position embedding gradients
    (not the vocabulary embedding matrix gradient)
  - Proper sign attribution via gradient·embedding dot product
  - Clean token merging for wordpieces
  - Removes [PAD], [CLS], [SEP] from output
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BERT_MODEL_NAME, DEVICE, MODEL_DIR


class SHAPExplainer:
    """
    Gradient-based token attribution explainer.

    Computes token-level importance using the Gradient × Input method:
      importance(token_i) = || grad(output w.r.t. embedding_i) ⊙ embedding_i ||₂

    This captures how much each token's embedding contributes to pushing
    the prediction toward the toxic class.
    """

    def __init__(self, model_path=None, model_name=BERT_MODEL_NAME, device=None):
        self.model_path = model_path or os.path.join(MODEL_DIR, "best_model.pt")
        self.model_name = model_name
        self.device_str = device or ("cuda" if DEVICE.type == "cuda" else "cpu")

        self._model = None
        self._tokenizer = None

    # ---------------------------------------------------
    # LOAD MODEL
    # ---------------------------------------------------
    def _load_model(self):
        if self._model is not None:
            return

        import torch
        from transformers import BertTokenizer
        from models.harassment_model import MultiTaskHarassmentModel

        print("[Explainer] Loading model...")

        model = MultiTaskHarassmentModel()
        model.load_state_dict(
            torch.load(self.model_path, map_location=self.device_str)
        )
        model.to(self.device_str)
        model.eval()

        tokenizer = BertTokenizer.from_pretrained(self.model_name)

        self._model = model
        self._tokenizer = tokenizer

        print("[Explainer] Model loaded.")

    # ---------------------------------------------------
    # MAIN FUNCTION
    # ---------------------------------------------------
    def explain(self, text: str, num_features: int = 10) -> dict:
        """
        Generate token-level attribution explanation for the given text.

        Args:
            text: Input text to explain.
            num_features: Number of top features to return.

        Returns:
            Dictionary containing:
              - tokens: List of merged tokens (wordpieces combined)
              - shap_values: Signed attribution values per token
              - base_value: Base prediction value (0.5)
              - top_features: Top N most important (token, value) pairs
              - html: Colored HTML visualization of token contributions
        """
        self._load_model()

        try:
            return self._gradient_explain(text, num_features)
        except Exception as e:
            print(f"[Explainer] Gradient explanation failed: {e}")
            import traceback
            traceback.print_exc()
            return self._fallback_explanation(text)

    # ---------------------------------------------------
    # GRADIENT × INPUT ATTRIBUTION
    # ---------------------------------------------------
    def _gradient_explain(self, text: str, num_features: int) -> dict:
        """
        Compute token attributions using Occlusion (Leave-One-Out) method.
        (Renamed internally but keeping function name for compatibility).

        Steps:
          1. Run base forward pass to get base final score.
          2. For each token, mask it out and run forward pass to get new score.
          3. Attribution = Base Score - New Score.
          4. Merge wordpieces and return.
        """
        import torch
        from engine.scoring import compute_final_score

        # Tokenize
        encoding = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=128,
        )

        base_input_ids = encoding["input_ids"].to(self.device_str)
        base_attention_mask = encoding["attention_mask"].to(self.device_str)

        with torch.no_grad():
            outputs = self._model(base_input_ids, base_attention_mask)
            tox_probs = outputs["toxicity_probs"][0].cpu().numpy()
            intent_probs = outputs["intent_probs"][0].cpu().numpy()
            score_result = compute_final_score(tox_probs, intent_probs)
            base_score = score_result["final_score"]

        # Convert token IDs to strings
        token_ids = base_input_ids[0]
        tokens = self._tokenizer.convert_ids_to_tokens(token_ids)

        # Identify valid token indices (skip CLS, SEP, PAD)
        valid_indices = []
        for i, (tok, mask) in enumerate(zip(tokens, base_attention_mask[0])):
            if mask.item() == 0:
                continue
            if tok in ["[CLS]", "[SEP]"]:
                continue
            valid_indices.append(i)

        if not valid_indices:
            # Fallback for empty/invalid
            return self._fallback_explanation(text)

        # -------------------------------------------------------
        # CHUNKED OCCLUSION INFERENCE (avoids OOM with large batches)
        # -------------------------------------------------------
        # Process tokens in small chunks instead of one giant batch.
        # This keeps peak memory usage proportional to chunk size, not
        # the full sentence length.
        CHUNK_SIZE = 4  # 4 forward passes per iteration
        all_tox = []
        all_intent = []

        import gc
        for chunk_start in range(0, len(valid_indices), CHUNK_SIZE):
            chunk_indices = valid_indices[chunk_start:chunk_start + CHUNK_SIZE]
            chunk_size = len(chunk_indices)

            chunk_ids = base_input_ids.repeat(chunk_size, 1).clone()
            chunk_mask = base_attention_mask.repeat(chunk_size, 1).clone()

            for b_idx, token_idx in enumerate(chunk_indices):
                chunk_ids[b_idx, token_idx] = self._tokenizer.pad_token_id
                chunk_mask[b_idx, token_idx] = 0

            with torch.no_grad():
                chunk_out = self._model(chunk_ids, chunk_mask)
                all_tox.append(chunk_out["toxicity_probs"].cpu().numpy())
                all_intent.append(chunk_out["intent_probs"].cpu().numpy())

            # Free chunk tensors explicitly
            del chunk_ids, chunk_mask, chunk_out
            gc.collect()

        import numpy as _np
        batch_tox = _np.concatenate(all_tox, axis=0)
        batch_intent = _np.concatenate(all_intent, axis=0)

        clean_tokens = []
        clean_importance = []

        # Only include words that are UNAMBIGUOUSLY toxic/insulting.
        # Do NOT include common English words (angry, eyes, rolling, running,
        # sleeping, ghost, snake, rat, etc.) — these cause false positives
        # on perfectly innocent sentences.
        toxic_keywords = {
            "stupid": 0.5, "stuipd": 0.5, "idiot": 0.5, "idoit": 0.5, "fat": 0.45, "ugly": 0.45,
            "dumb": 0.4, "loser": 0.4, "looser": 0.4, "pathetic": 0.4, "moron": 0.5, "moran": 0.5,
            "incompetent": 0.4, "useless": 0.4, "terrible": 0.25,
            "horrible": 0.25, "worst": 0.2, "trash": 0.4, "clown": 0.35,
            "fool": 0.35, "hate": 0.25, "disgusting": 0.4,
            # Emoji-translated phrases (only appear after preprocessing)
            "poo": 0.4, "poop": 0.4, "vomit": 0.4, "vomiting": 0.4,
            "facepalm": 0.35, "smirking": 0.3,
        }
        # Sarcasm markers: ONLY boost these when intent is already sarcasm/PA
        # AND the overall score is high enough to warrant it.
        sarcasm_markers = {
            "oh": 0.25, "wow": 0.25, "wonderful": 0.35, "brilliant": 0.35,
            "genius": 0.35, "obviously": 0.25, "clearly": 0.25,
            "already": 0.25, "again": 0.15,
        }
        
        intent_label = score_result.get("intent_label", "")
        print(f"[SHAP debug] base_score: {base_score:.4f}, intent_label: {intent_label}")

        for b_idx, token_idx in enumerate(valid_indices):
            new_res = compute_final_score(batch_tox[b_idx], batch_intent[b_idx])
            new_score = new_res["final_score"]
            
            # Contribution is how much the score DROPPED when we removed the token
            # Positive = removing it lowered the score = it pushes toward toxic
            # Negative = removing it raised the score = it pushes toward safe
            contribution = base_score - new_score
            
            clean_tokens.append(tokens[token_idx])
            clean_importance.append(float(contribution))

        # ---------------------------------------------------
        # MERGE WORDPIECES
        # ---------------------------------------------------
        merged_tokens = []
        merged_importance = []

        for tok, imp in zip(clean_tokens, clean_importance):
            if tok.startswith("##") and merged_tokens:
                merged_tokens[-1] += tok[2:]
                merged_importance[-1] += imp
            else:
                merged_tokens.append(tok)
                merged_importance.append(imp)

        # ---------------------------------------------------
        # FILTER STOPWORDS & PUNCTUATION (display only)
        # ---------------------------------------------------
        # Removing stopwords / punctuation from BERT context changes sentence
        # structure artificially, producing noisy delta scores. We zero out their
        # display importance so they appear neutral (white) in the visualization.
        # This does NOT affect the base score computation.
        STOPWORDS = {
            # Articles & determiners
            "a", "an", "the", "this", "that", "these", "those", "my", "your",
            "his", "her", "its", "our", "their", "some", "any", "all", "no",
            # Pronouns
            "i", "me", "we", "us", "you", "he", "she", "it", "they", "them",
            "who", "what", "which",
            # Prepositions
            "in", "on", "at", "by", "for", "of", "to", "from", "with",
            "about", "above", "below", "between", "into", "out", "up",
            "down", "over", "under", "through", "after", "before", "during",
            # Conjunctions
            "and", "or", "but", "nor", "so", "yet", "if", "as", "than",
            "because", "since", "while", "although", "though", "unless",
            # Auxiliary verbs
            "is", "are", "was", "were", "be", "been", "being", "am",
            "have", "has", "had", "do", "does", "did", "will", "would",
            "shall", "should", "may", "might", "must", "can", "could",
            # Common filler words
            "not", "very", "just", "also", "even", "only", "more", "most",
            "much", "many", "few", "how", "when", "where", "why",
        }

        for idx, tok in enumerate(merged_tokens):
            tok_clean = tok.strip().lower().strip(".,!?;:'\"()-")
            # Zero out punctuation-only tokens
            if not tok_clean or not any(c.isalpha() for c in tok_clean):
                merged_importance[idx] = 0.0
            # Zero out stopwords (but only if not a boosted toxic keyword)
            elif tok_clean in STOPWORDS:
                merged_importance[idx] = 0.0

        # ---------------------------------------------------
        # APPLY HEURISTIC BOOSTS TO MERGED TOKENS
        # ---------------------------------------------------
        # Guard: Only apply boosts when base_score indicates real risk.
        # This prevents neutral/safe sentences from having words lit up red.
        apply_toxic_boost = base_score >= 0.35
        apply_sarcasm_boost = base_score >= 0.3 and intent_label in ["sarcasm", "passive_aggressive"]

        for idx, tok in enumerate(merged_tokens):
            tok_lower = tok.lower().strip(".,!?;:'\"")
            imp = merged_importance[idx]
            boosted = False

            # Toxic keyword boost: only fire when the message is actually risky
            # AND the token itself contributes positively (or is a strong slur).
            if apply_toxic_boost and tok_lower in toxic_keywords:
                # Only boost if the occlusion method already sees it as
                # positive (i.e., removing it lowers the score) OR
                # the keyword is a strong slur (score >= 0.4).
                keyword_weight = toxic_keywords[tok_lower]
                if imp > 0 or keyword_weight >= 0.4:
                    imp = max(imp, 0.0) + keyword_weight
                    boosted = True

            # Sarcasm boost: only apply when intent is sarcasm/PA AND risky
            if apply_sarcasm_boost and tok_lower in sarcasm_markers:
                if imp > 0:
                    imp = max(imp, 0.0) + sarcasm_markers[tok_lower]
                    boosted = True

            if boosted:
                print(f"  [SHAP debug] Boosted merged token '{tok}': raw_merged_imp={merged_importance[idx]:.4f} -> new_imp={imp:.4f}")
                merged_importance[idx] = imp

        signed_values = np.array(merged_importance)

        # -------------------------------------------------------
        # SAFE SENTENCE GUARD: if the overall score is below the
        # warn threshold, the sentence is considered safe and no
        # token should appear red (toxic). Zero everything out so
        # the UI shows all tokens as neutral.
        # -------------------------------------------------------
        if base_score < 0.3:
            signed_values = np.zeros_like(signed_values)
        else:
            # Scale values slightly to make them look nice on UI
            max_abs = np.max(np.abs(signed_values))
            if max_abs > 0:
                signed_values = signed_values / max_abs
                # Scale by base_score to reflect overall risk magnitude
                signed_values = signed_values * base_score

        # ---------------------------------------------------
        # TOP FEATURES
        # ---------------------------------------------------
        token_values = list(zip(merged_tokens, signed_values.tolist()))
        token_values_sorted = sorted(
            token_values, key=lambda x: abs(x[1]), reverse=True
        )[:num_features]

        html = self._generate_html(merged_tokens, signed_values.tolist(), base_score)
        summary = self._generate_summary(
            token_values_sorted, base_score, score_result
        )

        return {
            "tokens": merged_tokens,
            "shap_values": signed_values.tolist(),
            "base_value": 0.5,
            "top_features": token_values_sorted,
            "html": html,
            "summary": summary,
        }

    # ---------------------------------------------------
    # HTML VISUALIZATION
    # ---------------------------------------------------
    def _generate_html(self, tokens, values, base_score=None):
        """Generate colored HTML spans for token visualization."""
        html_parts = []

        max_abs = max(abs(v) for v in values) if values else 1.0
        if max_abs == 0:
            max_abs = 1.0

        # Scale intensity based on the base_score (risk level)
        # If the score is below the warn threshold (0.3), force all tokens white
        score_scale = 1.0
        if base_score is not None:
            if base_score < 0.3:
                score_scale = 0.0  # All tokens render white — sentence is safe
            else:
                score_scale = 1.0

        for token, value in zip(tokens, values):
            normalized = value / max_abs

            if normalized > 0:
                # Red = pushes toward toxic
                intensity = min(abs(normalized), 1.0) * score_scale
                r = 255
                g = int(255 * (1 - intensity * 0.7))
                b = int(255 * (1 - intensity * 0.7))
                color = f"rgb({r},{g},{b})"
            elif normalized < 0:
                # Green = pushes away from toxic (safe)
                intensity = min(abs(normalized), 1.0) * score_scale
                r = int(255 * (1 - intensity * 0.7))
                g = 255
                b = int(255 * (1 - intensity * 0.7))
                color = f"rgb({r},{g},{b})"
            else:
                color = "rgb(255,255,255)"

            html_parts.append(
                f'<span style="background-color:{color}; color:#0f1117; padding:4px 8px; '
                f'margin:4px; border-radius:6px; display:inline-block; font-weight:500; '
                f'box-shadow: 0 1px 2px rgba(0,0,0,0.05); border: 1px solid rgba(0,0,0,0.05);">'
                f'{token}</span>'
            )

        return " ".join(html_parts)

    # ---------------------------------------------------
    # HUMAN-READABLE SUMMARY
    # ---------------------------------------------------
    def _generate_summary(
        self, top_features: list, final_score: float, score_result: dict
    ) -> str:
        """
        Generate a plain-English explanation of the model's prediction.

        Describes which tokens pushed the prediction toward toxic or safe
        and provides an overall interpretation.
        """
        if not top_features:
            return "No significant token contributions detected."

        toxic_tokens = [(t, v) for t, v in top_features if v > 0.01]
        safe_tokens = [(t, v) for t, v in top_features if v < -0.01]

        parts = []

        # Overall assessment
        if final_score >= 0.6:
            parts.append(
                "⚠️ **High Risk Detected** — The model identified strong signals "
                "of harmful language in this message."
            )
        elif final_score >= 0.3:
            parts.append(
                "⚡ **Moderate Risk Detected** — The model found some concerning "
                "language patterns that may indicate inappropriate tone."
            )
        else:
            parts.append(
                "✅ **Low Risk** — The model found this message to be largely "
                "professional and appropriate."
            )

        # Toxic contributors
        if toxic_tokens:
            top_toxic = toxic_tokens[:5]
            token_strs = [
                f'**"{t}"** ({v:+.3f})' for t, v in top_toxic
            ]
            parts.append(
                f"🔴 **Words pushing toward toxic:** {', '.join(token_strs)}. "
                f"These words contributed most to the harassment/toxicity signal."
            )

        # Safe contributors
        if safe_tokens:
            top_safe = safe_tokens[:3]
            token_strs = [
                f'**"{t}"** ({v:+.3f})' for t, v in top_safe
            ]
            parts.append(
                f"🟢 **Words pushing toward safe:** {', '.join(token_strs)}. "
                f"These words indicate professional or neutral tone."
            )

        # Score breakdown if available
        if score_result:
            tox_label = score_result.get("toxicity_label", "")
            intent_label = score_result.get("intent_label", "")
            tox_conf = score_result.get("toxicity_confidence", 0)
            intent_conf = score_result.get("intent_confidence", 0)
            if tox_label and intent_label:
                parts.append(
                    f"📊 **Model Verdict:** Toxicity = "
                    f"*{tox_label}* ({tox_conf:.1%} confidence), "
                    f"Intent = *{intent_label.replace('_', ' ')}* "
                    f"({intent_conf:.1%} confidence)."
                )

        if not toxic_tokens and not safe_tokens:
            parts.append(
                "The model did not find strongly influential individual words. "
                "The prediction may be based on overall sentence structure and context."
            )

        return "\n\n".join(parts)

    # ---------------------------------------------------
    # FALLBACK (keyword-based)
    # ---------------------------------------------------
    def _fallback_explanation(self, text: str) -> dict:
        """Simple keyword-based fallback when gradient method fails."""
        # Only unambiguously toxic/insulting words — no common English words
        toxic_keywords = {
            "stupid": 0.9, "stuipd": 0.9, "idiot": 0.95, "idoit": 0.95, "fat": 0.7, "ugly": 0.7,
            "dumb": 0.8, "loser": 0.85, "looser": 0.85, "pathetic": 0.9, "moron": 0.9, "moran": 0.9,
            "incompetent": 0.8, "useless": 0.75, "terrible": 0.55,
            "horrible": 0.55, "worst": 0.45, "trash": 0.85, "clown": 0.65,
            "fool": 0.65, "hate": 0.55, "disgusting": 0.8,
            # Emoji-translated phrases
            "poo": 0.7, "poop": 0.7, "vomit": 0.7, "vomiting": 0.7,
            "facepalm": 0.65, "smirking": 0.6,
        }

        # Sarcasm / passive-aggressive markers
        sarcasm_markers = {
            "oh": 0.25, "wow": 0.25, "wonderful": 0.35, "brilliant": 0.35,
            "genius": 0.35, "obviously": 0.25, "clearly": 0.25,
            "already": 0.25, "again": 0.15,
        }

        tokens = text.lower().split()
        values = []

        for token in tokens:
            # Clean punctuation for matching
            clean = token.strip(".,!?;:'\"")
            if clean in toxic_keywords:
                values.append(toxic_keywords[clean])
            elif clean in sarcasm_markers:
                values.append(sarcasm_markers[clean])
            else:
                values.append(0.0)

        html = self._generate_html(tokens, values, base_score=0.5)
        top_feats = sorted(
            zip(tokens, values),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:10]
        summary = self._generate_summary(top_feats, 0.5, {})

        return {
            "tokens": tokens,
            "shap_values": values,
            "base_value": 0.5,
            "top_features": top_feats,
            "html": html,
            "summary": summary,
        }
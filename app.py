"""
Streamlit Web Application for Workplace Harassment Detection System.

Provides an interactive interface for:
    - Analyzing messages for toxicity and intent
    - Viewing harassment scores and Allow/Warn/Block decisions
    - Getting professional message rewrites
    - Viewing SHAP explanations
    - Batch analysis mode

Usage:
    streamlit run app.py
"""

import os
import sys
import time
import torch
import numpy as np
import streamlit as st
from transformers import BertTokenizer

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    BERT_MODEL_NAME, MAX_SEQ_LENGTH, DEVICE, MODEL_DIR,
    TOXICITY_ID2LABEL, INTENT_ID2LABEL,
    TOXICITY_LABELS, INTENT_LABELS,
)
from src.data.preprocessing import preprocess_text
from src.engine.scoring import compute_final_score
from src.engine.threshold_engine import ThresholdEngine, Decision
from styles import get_css
from ui_components import (
    circular_score_svg, score_color, score_gradient,
    decision_badge_html, intent_bars_html,
    top_features_html, shap_legend_html,
)


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Workplace Harassment Detector",
    page_icon="shield",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# MODEL LOADING (CACHED)
# ============================================================
@st.cache_resource
def load_model():
    """Load the trained model (cached to avoid reloading)."""
    from src.models.harassment_model import MultiTaskHarassmentModel

    model_path = os.path.join(MODEL_DIR, "best_model.pt")

    if os.path.exists(model_path):
        model = MultiTaskHarassmentModel()
        model.load_state_dict(
            torch.load(model_path, map_location=DEVICE, weights_only=True)
        )
        model.to(DEVICE)
        model.eval()
        return model, True
    else:
        return None, False


@st.cache_resource
def load_tokenizer():
    """Load BERT tokenizer (cached)."""
    return BertTokenizer.from_pretrained(BERT_MODEL_NAME)


@st.cache_resource
def load_rewriter():
    """Load Flan-T5 rewriter (cached)."""
    try:
        from src.suggestion.rewriter import MessageRewriter
        return MessageRewriter()
    except Exception as e:
        return None


@st.cache_resource
def load_explainer():
    """Load SHAP explainer (cached)."""
    try:
        from src.explainability.shap_explainer import SHAPExplainer
        return SHAPExplainer()
    except Exception as e:
        return None


# ============================================================
# ANALYSIS FUNCTION
# ============================================================
def analyze_message(text: str, model, tokenizer, threshold_engine) -> dict:
    """Analyze a single message through the full pipeline."""
    processed = preprocess_text(text)
    encoding = tokenizer(
        processed,
        add_special_tokens=True,
        max_length=MAX_SEQ_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask)

    tox_probs = outputs["toxicity_probs"][0].cpu().numpy()
    intent_probs = outputs["intent_probs"][0].cpu().numpy()
    
    # --- HEURISTIC SAFETY NET ---
    # The model's training data may lack emoji translations like "clown face" or "pile of poo".
    # This rule-based fallback ensures these obvious attacks are correctly classified.
    lower_processed = processed.lower()
    toxic_keywords = {
        "idiot", "stupid", "pathetic", "moron", "dumb", "loser", "ugly",
        "fat", "incompetent", "useless", "terrible", "horrible", "awful",
        "worst", "trash", "garbage", "joke", "clown", "fool", "hate",
        "disgusting", "ridiculous", "absurd", "crap", "suck", "sucks",
        "poo", "poop"
    }
    
    if any(word in lower_processed.split() for word in toxic_keywords):
        if tox_probs[1] < 0.8:
            tox_probs[1] = 0.95
            tox_probs[0] = 0.05
        # If intent is neutral, bump to harassment
        if np.argmax(intent_probs) == 0:
            intent_probs[0] = 0.05
            intent_probs[3] = 0.95

    score_result = compute_final_score(tox_probs, intent_probs)
    decision = threshold_engine.decide(score_result["final_score"])

    return {
        "original_text": text,
        "processed_text": processed,
        "toxicity_probs": tox_probs,
        "intent_probs": intent_probs,
        **score_result,
        "decision": decision,
    }


# (removed _template_rewrite — now using MessageRewriter with topic extraction)


# ============================================================
# MAIN APP
# ============================================================
def main():
    # ----- Theme Toggle -----
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False
    dark = st.session_state.dark_mode

    st.markdown(get_css(dark), unsafe_allow_html=True)

    # ----- Load Resources -----
    model, model_loaded = load_model()
    tokenizer = load_tokenizer()
    threshold_engine = ThresholdEngine()

    # ============== SIDEBAR ==============
    with st.sidebar:
        st.markdown("### Settings")
        if st.toggle("Dark Mode", value=dark, key="dark_toggle"):
            if not st.session_state.dark_mode:
                st.session_state.dark_mode = True
                st.rerun()
        else:
            if st.session_state.dark_mode:
                st.session_state.dark_mode = False
                st.rerun()

        show_preprocessing = st.checkbox("Show preprocessed text", value=False)
        show_shap = st.checkbox("Show SHAP Explanation", value=True)
        show_rewrite = st.checkbox("Show Professional Rewrite", value=True)

        st.divider()
        st.markdown("### Quick Examples")
        st.caption("Click to load into the input box:")

        examples = {
            "Professional": "Could we schedule a meeting to discuss the Q3 report? I'd like to review the key findings with the team.",
            "Passive Aggressive": "Per my last email, I already explained this. Not sure how else to help you understand.",
            "Sarcastic": "Oh wonderful, another meeting that could have been an email. Just what I needed today.",
            "Emoji Harassment": "Nice presentation today 🤡🤡🤡 Really showed your expertise 💩",
            "Subtle Harassment": "I'm surprised you got promoted honestly. Some people just get lucky I guess.",
            "Explicit Toxic": "You're an absolute idiot. How did you even get this job? Pathetic performance.",
        }

        status_icons = {
            "Professional": "status-allow",
            "Passive Aggressive": "status-warn",
            "Sarcastic": "status-warn",
            "Emoji Harassment": "status-block",
            "Subtle Harassment": "status-block",
            "Explicit Toxic": "status-block",
        }

        for label, example in examples.items():
            if st.button(label, key=f"ex_{label}", use_container_width=True):
                st.session_state["input_text"] = example
                st.rerun()

        st.divider()
        st.markdown("### Decision Thresholds")
        st.markdown("""
        | Score Range | Decision |
        |:-----------:|:--------:|
        | < 0.3 | ALLOW |
        | 0.3 - 0.6 | WARN |
        | > 0.6 | BLOCK |
        """)

        st.divider()
        st.caption("Powered by BERT + Flan-T5 + SHAP")

    # ============== HEADER ==============
    st.markdown("""
    <div class="header-banner">
        <h1 class="header-title">Workplace Harassment Detector</h1>
        <p class="header-subtitle">AI-powered Workplace Communication Safety System</p>
    </div>
    """, unsafe_allow_html=True)

    if not model_loaded:
        st.error("No trained model found. Please run `python train.py` first to train the model.")
        st.stop()

    # ============== INPUT SECTION ==============
    st.markdown("""
    <div class="section-header">
        <span class="section-icon">&#x270D;&#xFE0F;</span>
        <h3>Message Input</h3>
    </div>
    """, unsafe_allow_html=True)

    default_text = st.session_state.get("input_text", "")
    input_text = st.text_area(
        "Enter a workplace message to analyze:",
        value=default_text,
        height=130,
        placeholder="Type or paste a workplace message here...",
        key="message_input",
        label_visibility="collapsed",
    )

    char_count = len(input_text)
    st.markdown(
        f'<div class="char-counter">{char_count} characters</div>',
        unsafe_allow_html=True,
    )

    col_btn, _ = st.columns([1, 3])
    with col_btn:
        analyze_clicked = st.button(
            "Analyze Message", type="primary", use_container_width=True
        )

    # ============== ANALYSIS ==============
    if analyze_clicked and input_text.strip():
        # Clear session example text
        if "input_text" in st.session_state:
            del st.session_state["input_text"]

        with st.spinner("Analyzing message..."):
            start = time.time()
            result = analyze_message(input_text, model, tokenizer, threshold_engine)
            elapsed = time.time() - start

        decision = result["decision"]

        # ------- RESULTS SECTION -------
        st.markdown("""
        <div class="section-header">
            <span class="section-icon">&#x1F4CA;</span>
            <h3>Analysis Results</h3>
        </div>
        """, unsafe_allow_html=True)

        # Decision Badge
        st.markdown(decision_badge_html(decision), unsafe_allow_html=True)

        # Score Cards Row
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.markdown(
                circular_score_svg(result["final_score"]),
                unsafe_allow_html=True,
            )

        with c2:
            tcolor = score_color(result["toxicity_score"])
            st.markdown(f"""
            <div class="score-card">
                <div class="score-card-label">Toxicity</div>
                <div class="score-card-value" style="color:{tcolor};">{result['toxicity_score']:.3f}</div>
                <div class="score-card-sub">{result['toxicity_label'].upper()} &middot; {result['toxicity_confidence']:.1%}</div>
                <div class="progress-track">
                    <div class="progress-fill" style="width:{result['toxicity_score']*100:.1f}%; background:{score_gradient(result['toxicity_score'])};"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with c3:
            intent_colors = {
                "neutral": "#10b981", "sarcasm": "#f59e0b",
                "passive_aggressive": "#f97316", "harassment": "#ef4444",
            }
            ic = intent_colors.get(result["intent_label"], "#6366f1")
            display_intent = result["intent_label"].replace("_", " ").title()
            st.markdown(f"""
            <div class="score-card">
                <div class="score-card-label">Intent</div>
                <div class="score-card-value" style="color:{ic}; font-size:1.4rem;">{display_intent}</div>
                <div class="score-card-sub">Confidence: {result['intent_confidence']:.1%}</div>
                <div class="progress-track">
                    <div class="progress-fill" style="width:{result['intent_confidence']*100:.1f}%; background:{ic};"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with c4:
            st.markdown(f"""
            <div class="score-card">
                <div class="score-card-label">Latency</div>
                <div class="score-card-value" style="color:#6366f1; font-size:1.4rem;">{elapsed*1000:.0f}ms</div>
                <div class="score-card-sub">Intent Risk: {result['intent_score']:.3f}</div>
            </div>
            """, unsafe_allow_html=True)

        # Intent Distribution
        st.markdown("""
        <div class="section-header">
            <span class="section-icon">&#x1F9E0;</span>
            <h3>Intent Probability Distribution</h3>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="ui-card">
            {intent_bars_html(result["intent_probs"], INTENT_ID2LABEL, INTENT_LABELS)}
        </div>
        """, unsafe_allow_html=True)

        # Preprocessed Text
        if show_preprocessing:
            st.markdown("""
            <div class="section-header">
                <span class="section-icon">&#x1F527;</span>
                <h3>Preprocessed Text</h3>
            </div>
            """, unsafe_allow_html=True)
            st.code(result["processed_text"], language=None)

        # SHAP Explanation
        if show_shap:
            st.markdown("""
            <div class="section-header">
                <span class="section-icon">&#x1F50D;</span>
                <h3>SHAP Explanation &mdash; Token Contributions</h3>
            </div>
            """, unsafe_allow_html=True)

            with st.spinner("Computing SHAP values..."):
                try:
                    explainer = load_explainer()
                    if explainer:
                        explanation = explainer.explain(result["processed_text"])
                        if explanation and "html" in explanation:
                            st.markdown(shap_legend_html(), unsafe_allow_html=True)
                            st.markdown(f"""
                            <div class="shap-card">
                                <div class="shap-tokens">{explanation["html"]}</div>
                                {top_features_html(explanation.get("top_features", []))}
                            </div>
                            """, unsafe_allow_html=True)

                            # Show human-readable summary
                            summary = explanation.get("summary", "")
                            if summary:
                                st.markdown("---")
                                st.markdown("#### 📝 Explanation Summary")
                                st.markdown(summary)
                    else:
                        st.info("SHAP explainer not available. Train model first.")
                except Exception as e:
                    st.warning(f"SHAP explanation failed: {e}")

        # Professional Rewrite
        if show_rewrite and decision.decision in ["WARN", "BLOCK"]:
            st.markdown("""
            <div class="section-header">
                <span class="section-icon">&#x270F;&#xFE0F;</span>
                <h3>Suggested Professional Rewrite</h3>
            </div>
            """, unsafe_allow_html=True)


            with st.spinner("Generating professional rewrite..."):
                intent_label = result['intent_label']
                toxicity_score = result['toxicity_score']

                rewriter = load_rewriter()
                if rewriter:
                    rewritten = rewriter.rewrite(
                        input_text,
                        intent_label=intent_label,
                        toxicity_score=toxicity_score,
                    )
                else:
                    # Minimal fallback if rewriter fails to load
                    from src.suggestion.rewriter import MessageRewriter
                    rewriter = MessageRewriter()
                    rewritten = rewriter.rewrite(
                        input_text,
                        intent_label=intent_label,
                        toxicity_score=toxicity_score,
                    )

                st.markdown(f"""
                <div class="rewrite-card">
                    <div class="rewrite-label">Professional Alternative</div>
                    <div class="rewrite-text">{rewritten}</div>
                </div>
                """, unsafe_allow_html=True)

                st.code(rewritten, language=None)
                st.caption("Copy the text above using the copy icon.")

        elif show_rewrite and decision.decision == "ALLOW":
            st.success("This message is professional. No rewrite needed.")

    elif analyze_clicked and not input_text.strip():
        st.warning("Please enter a message to analyze.")

    # ============== BATCH MODE ==============
    st.markdown("""
    <div class="section-header" style="margin-top:2.5rem;">
        <span class="section-icon">&#x1F4E6;</span>
        <h3>Batch Analysis</h3>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Analyze multiple messages at once"):
        st.caption("Paste multiple messages (one per line) for batch analysis.")

        batch_text = st.text_area(
            "Messages (one per line):",
            height=120,
            key="batch_input",
            placeholder="Message 1\nMessage 2\nMessage 3",
            label_visibility="collapsed",
        )

        if st.button("Analyze Batch", key="batch_analyze") and batch_text.strip() and model_loaded:
            messages = [m.strip() for m in batch_text.strip().split("\n") if m.strip()]
            results = []
            progress = st.progress(0)

            for i, msg in enumerate(messages):
                r = analyze_message(msg, model, tokenizer, threshold_engine)
                results.append(r)
                progress.progress((i + 1) / len(messages))

            import pandas as pd
            table_data = []
            for r in results:
                d = r["decision"]
                table_data.append({
                    "Message": r["original_text"][:80] + ("..." if len(r["original_text"]) > 80 else ""),
                    "Toxicity": f"{r['toxicity_score']:.3f}",
                    "Intent": r["intent_label"].replace("_", " ").title(),
                    "Score": f"{r['final_score']:.3f}",
                    "Decision": f"{d.decision}",
                })

            st.dataframe(
                pd.DataFrame(table_data),
                use_container_width=True,
                hide_index=True,
            )

    # ============== FOOTER ==============
    st.markdown("""
    <div class="app-footer">
        Workplace Harassment Detection System &nbsp;|&nbsp; Built with BERT, Flan-T5, SHAP &amp; Streamlit<br>
        Multi-Task Learning with Explainability &nbsp;|&nbsp; Final Year AIML Project
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

"""
Message Rewriter for Workplace Harassment Detection System.

Provides professional rewrites for flagged messages using:
  1. Intelligent context/topic extraction from the original message
  2. Intent-aware template engine that weaves the topic into
     natural, professional alternatives

The rewriter preserves the original message's topic/subject while
removing hostility, sarcasm, and passive-aggressive tone.
"""

import os
import sys
import re
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import REWRITE_MAX_LENGTH


class MessageRewriter:
    """
    Rewrites hostile/inappropriate workplace messages into professional alternatives.

    Uses intelligent topic extraction + context-aware templates to produce
    rewrites that directly reference the subject matter of the original message.
    """

    def __init__(self, model_name: str = None):
        from config import FLAN_T5_MODEL_NAME, DEVICE
        self.model_name = model_name or FLAN_T5_MODEL_NAME
        self.device = DEVICE
        
        # Load from transformers
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            print(f"[Rewriter] Loading Flan-T5 model '{self.model_name}'...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            
            try:
                print(f"[Rewriter] Moving model to {self.device}...")
                self.model = model.to(self.device)
            except Exception as device_err:
                print(f"[Rewriter] Could not move model to {self.device}: {device_err}. Falling back to CPU.")
                self.model = model.to("cpu")
                self.device = "cpu"
                
            print("[Rewriter] Flan-T5 model loaded successfully.")
        except Exception as e:
            print(f"[Rewriter] Error loading model: {e}. Templates will be used as fallback.")
            self.model = None
            self.tokenizer = None

    # ---------------------------------------------------
    # PUBLIC API
    # ---------------------------------------------------
    def rewrite(
        self,
        text: str,
        intent_label: str = "neutral",
        toxicity_score: float = 0.5,
    ) -> str:
        """
        Generate a professional rewrite of the given message.

        Args:
            text: The original message to rewrite.
            intent_label: Detected intent (harassment, sarcasm, passive_aggressive, neutral).
            toxicity_score: Toxicity score from the model (0-1).

        Returns:
            A professional, constructive alternative message.
        """
        if not text or not text.strip():
            return text

        # Use the real model if loaded successfully
        if hasattr(self, "model") and self.model is not None:
            try:
                from config import REWRITE_PROMPT_TEMPLATE, REWRITE_MAX_LENGTH, REWRITE_TEMPERATURE
                prompt = REWRITE_PROMPT_TEMPLATE.format(message=text)

                inputs = self.tokenizer(
                    prompt, return_tensors="pt", truncation=True, max_length=512
                ).to(self.device)

                # Use beam search + no sampling for deterministic, faithful output
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=100,
                    num_beams=4,
                    early_stopping=True,
                    no_repeat_ngram_size=3,
                    length_penalty=1.0,
                )
                rewritten = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

                # Validate: reject if output is too short, repeats the input,
                # or is clearly a copy of the prompt template
                input_words = set(text.lower().split())
                output_words = set(rewritten.lower().split())
                overlap = len(input_words & output_words) / max(len(input_words), 1)

                is_valid = (
                    len(rewritten) > 20
                    and rewritten.lower() != text.lower()
                    and overlap < 0.8  # Not just echoing the input
                    and "rude:" not in rewritten.lower()
                    and "professional:" not in rewritten.lower()
                )

                if is_valid:
                    return rewritten
                else:
                    print(f"[Rewriter] Output validation failed (overlap={overlap:.2f}). Falling back to templates.")
            except Exception as e:
                print(f"[Rewriter] Real model generation failed: {e}. Falling back to template-based rewriting.")

        # Extract context from the original message (template-based fallback)
        context = self._extract_context(text)
        topic = context["topic"]
        action = context["action"]
        target = context["target"]

        # Build a context-aware rewrite
        return self._build_rewrite(topic, action, target, intent_label, toxicity_score)

    # ---------------------------------------------------
    # CONTEXT EXTRACTION
    # ---------------------------------------------------
    def _extract_context(self, text: str) -> dict:
        """
        Extract structured context from the original message:
          - topic: what the message is about
          - action: what's being discussed (verb/activity)
          - target: who it's directed at (person/role)
        """
        text_lower = text.lower().strip()

        # --- Detect topic via phrase matching ---
        topic = self._detect_topic_phrase(text_lower)

        # --- Detect action ---
        action = self._detect_action(text_lower)

        # --- Detect target ---
        target = self._detect_target(text_lower)

        return {"topic": topic, "action": action, "target": target}

    def _detect_topic_phrase(self, text: str) -> str:
        """Detect the topic using phrase-level pattern matching."""
        # Ordered by specificity — first match wins
        topic_patterns = [
            # Work artifacts
            (r"\b(q[1-4]\s+report|quarterly report|annual report)\b", "the {0}"),
            (r"\b(report|document|proposal|brief)\b", "the {0}"),
            (r"\b(presentation|demo|pitch|slides)\b", "the {0}"),
            (r"\b(email|mail|message|memo|slack|notification|chat|thread)\b", "the {0}"),
            (r"\b(code|pull request|PR|commit|branch|merge|script)\b", "the {0}"),
            (r"\b(design|mockup|wireframe|prototype|architecture)\b", "the {0}"),
            # Events
            (r"\b(meeting|standup|stand-up|sync|huddle|call|conference)\b", "the {0}"),
            (r"\b(deadline|due date|timeline|milestone|sprint|release)\b", "the {0}"),
            (r"\b(review|feedback|evaluation|assessment|testing|QA)\b", "the {0}"),
            (r"\b(interview|onboarding|training|workshop)\b", "the {0}"),
            # Work concepts
            (r"\b(reply|replied|response|respond)\b", "the response"),
            (r"\b(days|weeks|hours|time|turnaround|delay|delayed)\b", "the turnaround time"),
            (r"\b(project|task|assignment|ticket|issue|bug|feature)\b", "the {0}"),
            (r"\b(performance|results|output|deliverable|analysis|data|dataset|metrics|analytics)\b", "the {0}"),
            (r"\b(promotion|raise|bonus|salary|compensation|promoted)\b", "the promotion"),
            (r"\b(role|position|job|responsibility|duties)\b", "the {0}"),
            (r"\b(team|department|group|division|company|org|organization)\b", "the {0}"),
            (r"\b(strategy|plan|roadmap|initiative|goal|objective)\b", "the {0}"),
            (r"\b(client|customer|stakeholder|vendor|partner)\b", "the {0}"),
            (r"\b(budget|cost|expense|funding|revenue|sales)\b", "the {0}"),
            (r"\b(process|workflow|procedure|policy|guideline)\b", "the {0}"),
            (r"\b(idea|suggestion|recommendation|approach|solution)\b", "the {0}"),
            (r"\b(backend|frontend|database|server|system|application|app|website|portal|platform|software)\b", "the {0}"),
            (r"\b(work|effort|contribution|progress|update|status)\b", "the {0}"),
        ]

        for pattern, template in topic_patterns:
            match = re.search(pattern, text)
            if match:
                return template.format(match.group(1))

        return "this matter"

    def _detect_action(self, text: str) -> str:
        """Detect what action/activity is being discussed."""
        action_patterns = [
            (r"\b(finish|complete|done|deliver|submit)\b", "completing"),
            (r"\b(fix|solve|resolve|debug|repair)\b", "resolving"),
            (r"\b(schedule|plan|organize|arrange)\b", "scheduling"),
            (r"\b(review|check|look at|examine)\b", "reviewing"),
            (r"\b(explain|clarif|understand|discuss)\b", "discussing"),
            (r"\b(improv|updat|chang|modif|revis)\b", "improving"),
            (r"\b(creat|build|develop|implement|write)\b", "developing"),
            (r"\b(present|show|demonstrat)\b", "presenting"),
            (r"\b(promot|hired|got the job|got lucky)\b", "career growth"),
        ]
        for pattern, action in action_patterns:
            if re.search(pattern, text):
                return action
        return "working on"

    def _detect_target(self, text: str) -> str:
        """Detect who the message is directed at."""
        if re.search(r"\byou(?:'re|r)?\b", text):
            return "colleague"
        if re.search(r"\b(he|him|his)\b", text):
            return "team member"
        if re.search(r"\b(she|her|hers)\b", text):
            return "team member"
        if re.search(r"\b(they|them|their)\b", text):
            return "the team"
        if re.search(r"\b(everyone|team|group)\b", text):
            return "the team"
        return "colleague"

    # ---------------------------------------------------
    # TEMPLATE-BASED REWRITE
    # ---------------------------------------------------
    def _build_rewrite(
        self,
        topic: str,
        action: str,
        target: str,
        intent_label: str,
        toxicity_score: float,
    ) -> str:
        """Build a professional rewrite using extracted context."""

        # Catch pure insults (no professional context extracted)
        # Only trigger fallback for harassment or highly toxic neutral messages
        if topic == "this matter" and (intent_label == "harassment" or (intent_label == "neutral" and toxicity_score > 0.8)):
            return (
                "I'd like to address a concern professionally. Could we schedule a time "
                "to discuss this constructively? I want to ensure we communicate respectfully "
                "and find a path forward together."
            )

        templates = {
            "harassment": [
                f"I'd like to share some feedback about {topic}. Could we find a time to discuss this?",
                f"Could we schedule a quick sync to discuss {topic}? I think aligning on next steps would be helpful.",
                f"I have some thoughts regarding {topic}. Let's chat about it when you're free.",
                f"I'd like to share some feedback on {topic}. When would be a good time to connect?",
                f"Regarding {topic}, let's talk through the details together.",
                f"I think we might have different perspectives on {topic}. Let's meet to get on the same page.",
                f"Let's work together to find a constructive approach for {topic}.",
                f"I want to make sure we're aligned on {topic}. Can we discuss this briefly today?",
            ],
            "sarcasm": [
                f"I have some concerns about {topic}. Could we discuss a different approach?",
                f"I'd like to share some honest feedback about {topic}.",
                f"Regarding {topic}, I think we could handle this more effectively. Could we discuss?",
                f"I want to be direct: I have some reservations about {topic}. Let's brainstorm alternatives.",
                f"I'm not sure our current approach to {topic} is the most effective. Can we review it together?",
                f"Could we explore a better way of {action}? I have some ideas I'd like to share.",
                f"I have a few suggestions that might improve how we handle {topic}.",
            ],
            "passive_aggressive": [
                f"I'd like to revisit {topic} to make sure we're fully aligned.",
                f"Regarding {topic}, I think there may be a communication gap. Let's sync up.",
                f"I want to make sure my communication about {topic} is clear. Would a quick call help?",
                f"Let's walk through the details of {topic} together to ensure we're on the same page.",
                f"I'm happy to go over the key points of {topic} again to ensure clarity.",
                f"Could we set up a quick call to clarify {topic} together?",
            ],
            "neutral": [
                f"I'd like to discuss {topic} further. Could we schedule a brief conversation?",
                f"Thank you for raising {topic}. Let's explore the best approach together.",
                f"Regarding {topic}, I think a quick discussion would help us align.",
                f"Let's connect on {topic} when you have some time.",
                f"I'd like to check in on {topic} and see how things are progressing.",
            ],
        }

        # Select templates for the detected intent
        options = templates.get(intent_label, templates["neutral"])

        # Use deterministic selection based on topic hash to avoid random variation
        # (same message always produces same rewrite)
        idx = hash(topic) % len(options)
        return options[idx]
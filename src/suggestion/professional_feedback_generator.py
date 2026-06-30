"""
ProfessionalFeedbackGenerator — Final Production Model (Phi-3 via Ollama)

Connects to a local Ollama instance running Phi-3 to provide
highly advanced, single-stage rewriting of toxic/sarcastic workplace messages.
"""

import os
import sys
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    OLLAMA_API_URL,
    OLLAMA_MODEL,
    OLLAMA_PROMPT_TEMPLATE,
    OLLAMA_TEMPERATURE,
    OLLAMA_TOP_P,
    OLLAMA_NUM_PREDICT,
)


class ProfessionalFeedbackGenerator:
    """
    Model 3 (Final System): Connects to Ollama to rewrite messages using Phi-3 Mini.
    """

    def __init__(self):
        self.api_url = OLLAMA_API_URL
        self.model = OLLAMA_MODEL

    def rewrite(self, original_text: str) -> str:
        """
        Sends the message to Ollama for rewriting.

        Args:
            original_text: The toxic/sarcastic message.

        Returns:
            The professional rewritten message, or the original text if Ollama fails.
        """
        if not original_text or not original_text.strip():
            return original_text

        prompt = OLLAMA_PROMPT_TEMPLATE.format(input_text=original_text.strip())

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": OLLAMA_TEMPERATURE,
                "top_p": OLLAMA_TOP_P,
                "num_predict": OLLAMA_NUM_PREDICT,
                "stop": [
                    "Dear",
                    "Regards",
                    "Sincerely",
                    "Warm regards",
                    "Kind regards"
                ]
            }
        }

        try:
            response = requests.post(self.api_url, json=payload, timeout=90)
            response.raise_for_status()
            
            result = response.json().get("response", "").strip()
            
            import re
            
            # If the model includes preamble and wraps the actual rewrite in quotes
            if '"' in result and not (result.startswith('"') and result.endswith('"')):
                matches = re.findall(r'"([^"]+)"', result)
                if matches:
                    # Assume the longest quoted section is the actual rewrite
                    result = max(matches, key=len)
            
            # Clean up quotes if the model wrapped the whole thing
            result = result.strip('"\'')
            
            import re
            
            # Remove placeholders like [Name], [Recipient], etc.
            result = re.sub(r"\[.*?\]", "", result)
            
            # Remove greetings/signatures by removing common leading/trailing lines
            lines = result.split('\n')
            cleaned_lines = []
            for line in lines:
                lower_line = line.strip().lower()
                # Skip lines that are just greetings or sign-offs
                if any(lower_line.startswith(x) for x in ["dear", "hello", "hi", "warm regards", "kind regards", "sincerely", "regards", "best"]):
                    continue
                cleaned_lines.append(line.strip())
            
            result = " ".join(cleaned_lines)
            
            # Trim excessive whitespace
            result = re.sub(r"\s+", " ", result).strip()
            
            # Validate output length: keep only the first 2 sentences
            sentences = re.split(r'(?<=[.!?])\s+', result)
            if len(sentences) > 2:
                result = " ".join(sentences[:2]).strip()
            
            return result

        except requests.exceptions.ConnectionError:
            print("[Ollama] Connection error. Is Ollama running? Run `ollama run phi3:mini`.")
            return original_text
        except requests.exceptions.Timeout:
            print("[Ollama] Timeout error. Ollama took too long to respond.")
            return original_text
        except Exception as e:
            print(f"[Ollama] Unexpected error: {e}")
            return original_text

"""
Text preprocessing pipeline for the Workplace Harassment Detection System.

Handles:
- Text cleaning (lowercase, URL removal, whitespace normalization)
- Emoji-to-text conversion using the emoji library
- Contraction expansion
- Special character handling
"""

import re
import emoji


# ============================================================
# CONTRACTION MAPPING
# ============================================================
CONTRACTIONS = {
    "ain't": "am not", "aren't": "are not", "can't": "cannot",
    "couldn't": "could not", "didn't": "did not", "doesn't": "does not",
    "don't": "do not", "hadn't": "had not", "hasn't": "has not",
    "haven't": "have not", "he'd": "he would", "he'll": "he will",
    "he's": "he is", "i'd": "i would", "i'll": "i will",
    "i'm": "i am", "i've": "i have", "isn't": "is not",
    "it's": "it is", "let's": "let us", "mustn't": "must not",
    "shan't": "shall not", "she'd": "she would", "she'll": "she will",
    "she's": "she is", "shouldn't": "should not", "that's": "that is",
    "there's": "there is", "they'd": "they would", "they'll": "they will",
    "they're": "they are", "they've": "they have", "we'd": "we would",
    "we're": "we are", "we've": "we have", "weren't": "were not",
    "what'll": "what will", "what're": "what are", "what's": "what is",
    "what've": "what have", "where's": "where is", "who'd": "who would",
    "who'll": "who will", "who're": "who are", "who's": "who is",
    "who've": "who have", "won't": "will not", "wouldn't": "would not",
    "you'd": "you would", "you'll": "you will", "you're": "you are",
    "you've": "you have", "gonna": "going to", "wanna": "want to",
    "gotta": "got to", "lemme": "let me", "gimme": "give me",
    "kinda": "kind of", "sorta": "sort of", "dunno": "do not know",
    "tbh": "to be honest", "imo": "in my opinion", "imho": "in my humble opinion",
    "fyi": "for your information", "asap": "as soon as possible",
    "btw": "by the way", "smh": "shaking my head", "lol": "laughing out loud",
    "lmao": "laughing my ass off", "stfu": "shut the fuck up",
    "gtfo": "get the fuck out", "af": "as fuck", "ngl": "not gonna lie",
}


def emoji_to_text(text: str) -> str:
    """
    Convert emojis in text to their textual description.
    
    Example:
        "Nice job 🙂" → "nice job slightly smiling face"
    
    Args:
        text: Input text potentially containing emojis.
        
    Returns:
        Text with emojis replaced by their textual descriptions.
    """
    # Convert emojis to text codes like :slightly_smiling_face:
    demojized = emoji.demojize(text, delimiters=(" ", " "))
    # Clean up underscores from emoji names
    demojized = demojized.replace("_", " ")
    return demojized


def expand_contractions(text: str) -> str:
    """Expand contractions and common abbreviations."""
    words = text.split()
    expanded = []
    for word in words:
        lower_word = word.lower()
        if lower_word in CONTRACTIONS:
            expanded.append(CONTRACTIONS[lower_word])
        else:
            expanded.append(word)
    return " ".join(expanded)


def clean_text(text: str) -> str:
    """
    Clean and normalize text for model input.
    
    Steps:
        1. Convert to lowercase
        2. Convert emojis to text
        3. Expand contractions/abbreviations
        4. Remove URLs
        5. Remove HTML tags
        6. Remove user mentions and hashtag symbols
        7. Remove excessive punctuation
        8. Normalize whitespace
    
    Args:
        text: Raw input text.
        
    Returns:
        Cleaned and normalized text.
    """
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ""
    
    # Step 1: Lowercase
    text = text.lower()
    
    # Step 2: Emoji to text (before other cleaning)
    text = emoji_to_text(text)
    
    # Step 3: Expand contractions
    text = expand_contractions(text)
    
    # Step 4: Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)
    
    # Step 5: Remove HTML tags
    text = re.sub(r"<[^>]+>", "", text)
    
    # Step 6: Remove user mentions (@user) and hashtag symbols
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)  # Keep hashtag text, remove #
    
    # Step 7: Remove excessive punctuation (keep single instances)
    text = re.sub(r"([!?.]){2,}", r"\1", text)
    
    # Step 8: Remove special characters except basic punctuation
    text = re.sub(r"[^a-zA-Z0-9\s.,!?'-]", " ", text)
    
    # Step 9: Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    
    return text


def preprocess_text(text: str) -> str:
    """
    Full preprocessing pipeline for a single text input.
    
    This is the main entry point for preprocessing. It applies all
    cleaning steps in the correct order.
    
    Args:
        text: Raw input text.
        
    Returns:
        Fully preprocessed text ready for tokenization.
    """
    return clean_text(text)


def preprocess_batch(texts: list) -> list:
    """
    Preprocess a batch of texts.
    
    Args:
        texts: List of raw text strings.
        
    Returns:
        List of preprocessed text strings.
    """
    return [preprocess_text(t) for t in texts]

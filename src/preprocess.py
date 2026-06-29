"""Light text cleaning for bag-of-words models.

We deliberately keep preprocessing minimal: TF-IDF with proper
tokenization is robust, and aggressive cleaning (stemming, stopword
removal) removes sentiment signal in French (e.g. "pas", "ne" carry
negation). This choice is validated empirically in the notebook.
"""

from __future__ import annotations

import re
import unicodedata

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Remove URLs and HTML tags, normalize unicode and whitespace."""
    text = unicodedata.normalize("NFC", str(text))
    text = _URL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text)
    return text.strip()

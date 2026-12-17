"""Shared text cleaning function for both training and prediction."""
from html import unescape
import re

def clean_text(value: str) -> str:
    value = unescape(str(value)).lower()
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"[^a-z\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()

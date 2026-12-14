"""Text cleaning shared by dataset preparation, training and prediction."""

import html
import re

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Return a model-ready version of a short English sentence.

    URLs and user mentions are removed because they identify people or links,
    not sentiment. Hashtag words are kept (``#happy`` -> ``happy``) because
    they often carry the sentiment. The Keras tokenizer performs the final
    lower-casing and punctuation filtering during training and prediction.
    """
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = text.replace("#", " ")
    text = text.replace("RT ", " ")
    return _WHITESPACE_RE.sub(" ", text).strip()

import re
import unicodedata

DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")

def normalize(text: str) -> str:
    """Arabic ASR text normalization (applied to training targets and to BOTH sides before scoring)."""
    t = unicodedata.normalize("NFKC", text)
    t = DIACRITICS.sub("", t)          # remove diacritics (not in ArTST vocab)
    t = t.replace("\u0640", "")        # remove tatweel
    t = re.sub("[أإآٱ]", "ا", t)       # unify alef forms
    t = t.replace("ة", "ه")            # taa marbuta -> haa
    t = t.replace("ى", "ي")            # alef maqsura -> yaa
    t = t.lower()                      # English code-switches to lowercase
    t = re.sub(r"[^\w\s]", " ", t)     # remove punctuation incl. ... ، ؟
    t = t.replace("_", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return t

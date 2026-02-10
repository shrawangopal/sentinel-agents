import hashlib
from typing import List

def _stable_hash(token: str) -> int:
    # Stable across runs/platforms (unlike Python's built-in hash)
    h = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(h[:8], 16)

def tokenize(text: str) -> List[str]:
    text = text.lower().strip()
    out = []
    cur = []
    for ch in text:
        if ch.isalnum() or ch in ["_", "-"]:
            cur.append(ch)
        else:
            if cur:
                out.append("".join(cur))
                cur = []
    if cur:
        out.append("".join(cur))
    return out

def hashed_token_ids(text: str, vocab_size: int) -> List[int]:
    toks = tokenize(text)
    return [(_stable_hash(t) % vocab_size) for t in toks if t]


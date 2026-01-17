from dataclasses import dataclass
from typing import List

@dataclass
class Chunk:
    text: str
    chunk_idx: int


def chunk_words(text: str, max_tokens: int, overlap: int) -> List[Chunk]:
    words = (text or "").split()
    if not words:
        return []

    chunks: List[Chunk] = []
    start = 0
    idx = 0

    while start < len(words):
        end = min(start + max_tokens, len(words))
        chunk_text = " ".join(words[start:end]).strip()
        if chunk_text:
            chunks.append(Chunk(text=chunk_text, chunk_idx=idx))
            idx += 1

        if end >= len(words):
            break
        start = max(0, end - overlap)

    return chunks

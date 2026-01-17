from dataclasses import dataclass
from typing import List

@dataclass
class Source:
    sid: str
    source_file: str
    page: int
    snippet: str
    score: float


def make_sources(hits: list[dict]) -> list[Source]:
    sources: list[Source] = []
    for i, h in enumerate(hits, start=1):
        sources.append(
            Source(
                sid=f"S{i}",
                source_file=h.get("source_file", "unknown"),
                page=int(h.get("page") or 0),
                snippet=(h.get("chunk_text", "")[:650]).replace("\n", " ").strip(),
                score=float(h.get("score") or 0.0),
            )
        )
    return sources


def format_sources_md(sources: List[Source]) -> str:
    # Deduplicate by (file,page)
    seen = set()
    lines = []
    for s in sources:
        key = (s.source_file, s.page)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- **[{s.sid}]** `{s.source_file}` (page {s.page})")
    return "\n".join(lines)

"""색인 단계: 청크 → KURE 벡터 + 키워드 단어 → ChromaDB. CPU에서 리포트 1건(청크 수십 개)에 수십 초."""
from __future__ import annotations

from ..retrieval import store
from ..retrieval.keywords import tokenize
from ..retrieval.models import get_embedder


def index(report_id: str, chunks: list[dict]) -> int:
    if not chunks:
        store.delete_report(report_id)
        return 0
    emb = get_embedder().encode([c["text"] for c in chunks])
    return store.add_report(report_id, chunks, emb, tokenize([c["text"] for c in chunks]))

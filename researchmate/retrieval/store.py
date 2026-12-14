"""검색 저장소(ChromaDB). 청크 글, 메타데이터, KURE 벡터, 키워드 검색용 단어를 함께 저장한다.

- 리포트 단위로 넣고 뺀다. 같은 리포트를 다시 색인하면 기존 청크를 지우고 새로 넣는다(중복 없음).
- 색인이 바뀔 때마다 version 파일을 갱신한다. 화면은 이 값이 바뀌면 검색기를 다시 불러온다.
"""
from __future__ import annotations

import time

import numpy as np

from .. import config

COLLECTION = "report_chunks"
META_KEYS = ("chunk_id", "report_id", "source_firm", "sector", "report_date", "title", "source_url", "filename",
             "chunk_index", "total_chunks", "section", "page_start", "page_end", "block_types")
BATCH = 500


def _client():
    import chromadb
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.INDEX_DIR / "chroma"))


def collection():
    return _client().get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def _version_file():
    return config.INDEX_DIR / "version.txt"


def touch_version() -> None:
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    _version_file().write_text(str(time.time()), encoding="utf-8")


def version() -> str:
    f = _version_file()
    return f.read_text(encoding="utf-8") if f.exists() else "0"


def delete_report(report_id: str, col=None) -> int:
    col = col or collection()
    ids = col.get(where={"report_id": report_id}, include=[])["ids"]
    if ids:
        col.delete(ids=ids)
        touch_version()
    return len(ids)


def add_report(report_id: str, chunks: list[dict], embeddings: np.ndarray, tokens: list[list[str]]) -> int:
    assert len(chunks) == len(embeddings) == len(tokens)
    col = collection()
    delete_report(report_id, col)
    for s in range(0, len(chunks), BATCH):
        part = chunks[s:s + BATCH]
        metas = []
        for c, tk in zip(part, tokens[s:s + BATCH]):
            m = {k: c[k] for k in META_KEYS if c.get(k) is not None}   # ChromaDB는 None 값을 받지 않는다
            m["kw"] = " ".join(tk)
            metas.append(m)
        col.add(ids=[c["chunk_id"] for c in part], embeddings=embeddings[s:s + BATCH].tolist(),
                documents=[c["text"] for c in part], metadatas=metas)
    touch_version()
    return len(chunks)


def load_all() -> dict:
    """전체 청크: ids, documents, metadatas, embeddings(np.ndarray)"""
    col = collection()
    data = col.get(include=["documents", "metadatas", "embeddings"])
    emb = data.get("embeddings")
    emb = np.asarray(emb, dtype=np.float32) if emb is not None and len(emb) else np.zeros((0, 1024), np.float32)
    return {"ids": data["ids"], "documents": data["documents"], "metadatas": data["metadatas"], "embeddings": emb}

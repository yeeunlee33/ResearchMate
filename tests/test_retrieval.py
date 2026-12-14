import numpy as np
import pytest

from researchmate.retrieval.hybrid import HybridRetriever

ROWS = [
    ("하나증권", "반도체", "2026-10-02", "하나증권 HBM 수요 증가 메모리 가격 상승"),
    ("하나증권", "반도체", "2026-11-05", "하나증권 HBM 공급 부족 지속"),
    ("키움증권", "반도체", "2026-11-10", "키움증권 HBM 수요 둔화 우려"),
    ("키움증권", "자동차", "2026-11-12", "키움증권 완성차 관세 리스크"),
    ("대신증권", "자동차", "2026-11-15", "대신증권 완성차 판매 회복 관세"),
]


@pytest.fixture
def retriever(fake_embedder):
    texts = [r[3] for r in ROWS]
    data = {"ids": [f"r{i}:0" for i in range(len(ROWS))], "documents": texts,
            "metadatas": [{"chunk_id": f"r{i}:0", "report_id": f"r{i}", "source_firm": f, "sector": s,
                           "report_date": d, "kw": t.lower()} for i, (f, s, d, t) in enumerate(ROWS)],
            "embeddings": fake_embedder.encode(texts)}
    return HybridRetriever(data, fake_embedder)


def test_filters(retriever):
    got = retriever.search("HBM 수요", k=10, sectors=["반도체"])
    assert {d.metadata["sector"] for d in got} == {"반도체"}
    assert all(d.metadata["report_date"].startswith("2026-11")
               for d in retriever.search("HBM", k=10, period="2026-11"))
    assert retriever.search("HBM", k=10, sectors=["반도체"], firms=["대신증권"]) == []   # 명시 조건은 풀지 않는다


def test_auto_firm_filter_and_fallback(retriever):
    got = retriever.search("키움증권 HBM 전망", k=10)
    assert {d.metadata["source_firm"] for d in got} == {"키움증권"}
    got = retriever.search("삼성증권 HBM 전망", k=3)       # 자료 없는 증권사면 증권사 조건만 푼다
    assert len(got) == 3


def test_scores_and_order(retriever):
    got = retriever.search("완성차 관세", k=5, sectors=["자동차"])
    s = [d.metadata["retrieval_score"] for d in got]
    assert s == sorted(s, reverse=True) and "kw" not in got[0].metadata


def test_balanced_interleaves_firms(retriever):
    got = retriever.search("HBM 수요", k=3, sectors=["반도체"], balanced=True)
    assert got[0].metadata["source_firm"] != got[1].metadata["source_firm"]


def test_empty_index(fake_embedder):
    r = HybridRetriever({"ids": [], "documents": [], "metadatas": [], "embeddings": np.zeros((0, 64))}, fake_embedder)
    assert r.search("HBM") == []

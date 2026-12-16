"""하이브리드 검색기: KURE 벡터 점수 + BM25 키워드 점수.

질문 1개 처리
  1. 범위 좁히기(LLM 호출 없음): 산업, 발간 기간(YYYY 또는 YYYY-MM 접두어), 증권사.
     증권사는 인자로 주거나, 없으면 질문 속 이름을 찾는다. 질문에서 찾은 증권사의 청크가 없으면 증권사 조건만 푼다.
  2. 후보: 범위 안에서 벡터 상위 CANDIDATES개 ∪ 키워드 상위 CANDIDATES개
  3. 결합: 후보 전체의 벡터·키워드 점수를 각각 0~1로 맞추고(min-max) VECTOR_WEIGHT : 1-VECTOR_WEIGHT로 더한다.
     한쪽에만 나온 후보도 다른 쪽 점수를 실제로 계산해 쓴다(0점 처리하면 키워드로만 찾은 표 청크가 밀린다).
  4. balanced=True면 증권사별로 번갈아 뽑아 한 증권사에 치우치지 않게 한다(증권사 비교·공통 의견 질문).

규모가 리포트 수백 건(청크 수만 개) 이하라 벡터를 메모리에 올려 정확히 계산한다(근사 검색 오차 없음).
VECTOR_WEIGHT는 평가 질문셋(eval/)으로 조정한다.
"""
from __future__ import annotations

import numpy as np
from langchain_core.documents import Document

from ..firms import extract_firms
from . import store
from .keywords import BM25Index, tokenize

VECTOR_WEIGHT = 0.8
CANDIDATES = 300
DEFAULT_K = 40


def _minmax(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return x
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


class HybridRetriever:
    def __init__(self, data: dict, embedder):
        self.ids: list[str] = data["ids"]
        self.texts: list[str] = data["documents"]
        self.metas: list[dict] = data["metadatas"]
        self.emb: np.ndarray = data["embeddings"]
        self.embedder = embedder
        col = lambda k: np.array([(m.get(k) or "") for m in self.metas], dtype=object)
        self.firm, self.sector, self.date = col("source_firm"), col("sector"), col("report_date")
        self.rid = col("report_id")
        self.bm25 = BM25Index([(m.get("kw") or "").split() for m in self.metas])
        self.version = store.version()

    @classmethod
    def load(cls, embedder=None) -> "HybridRetriever":
        if embedder is None:
            from .models import get_embedder
            embedder = get_embedder()
        return cls(store.load_all(), embedder)

    def __len__(self) -> int:
        return len(self.ids)

    def firms(self) -> list[str]:
        return sorted(set(self.firm) - {""})

    def doc(self, i: int, **scores) -> Document:
        m = {k: v for k, v in self.metas[i].items() if k != "kw"}
        m.update({k: round(float(v), 4) for k, v in scores.items()})
        return Document(page_content=self.texts[i], metadata=m)

    def mask(self, sectors=None, period: str | None = None, firms=None, until: str | None = None,
             exclude_reports=None, period_end: str | None = None) -> np.ndarray:
        """until: 이 날짜(YYYY-MM-DD) 이전·당일 발간만. exclude_reports: 뺄 리포트 id(Agent가 과거 자료만 볼 때).
        period(YYYY 또는 YYYY-MM): 그 기간에 발간된 것만. period_end(YYYY-MM)가 있으면 period ~ period_end 월에 발간된 것."""
        m = np.ones(len(self.ids), bool)
        if until:
            m &= np.array([d <= until for d in self.date], bool)
        if exclude_reports:
            m &= ~np.isin(self.rid, list(exclude_reports))
        if sectors:
            m &= np.isin(self.sector, list(sectors))
        if period and period_end and len(period) == 7:
            m &= np.array([period <= d[:7] <= period_end for d in self.date], bool)
        elif period:
            m &= np.array([d.startswith(period) for d in self.date], bool)
        if firms:
            m &= np.isin(self.firm, list(firms))
        return m

    def search(self, query: str, k: int = DEFAULT_K, sectors: list[str] | None = None, period: str | None = None,
               firms: list[str] | None = None, balanced: bool = False, until: str | None = None,
               exclude_reports: list[str] | None = None, period_end: str | None = None) -> list[Document]:
        if not self.ids:
            return []
        auto = firms is None
        firms = extract_firms(query) if auto else firms
        mask = self.mask(sectors, period, firms, until, exclude_reports, period_end)
        if auto and firms and not mask.any():
            mask = self.mask(sectors, period, None, until, exclude_reports, period_end)   # 질문에서 찾은 증권사의 자료가 없으면 증권사 조건만 푼다
        pos = np.where(mask)[0]
        if len(pos) == 0:
            return []
        n = min(CANDIDATES, len(pos))

        q = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        vec = self.emb[pos] @ q
        kw_all = self.bm25.scores(tokenize([query])[0])
        kw = kw_all[pos] if len(kw_all) else np.zeros(len(pos))

        cand = np.unique(np.concatenate([np.argsort(-vec)[:n], np.argsort(-kw)[:n]]))
        total = VECTOR_WEIGHT * _minmax(vec[cand]) + (1 - VECTOR_WEIGHT) * _minmax(kw[cand])
        order = cand[np.argsort(-total, kind="stable")]
        score = dict(zip(cand.tolist(), total.tolist()))
        ranked = [(int(j), score[int(j)]) for j in order]
        if balanced:
            ranked = _interleave_by_firm(ranked, self.firm[pos])
        return [self.doc(int(pos[j]), vector_score=vec[j], bm25_score=kw[j], retrieval_score=s)
                for j, s in ranked[:k]]


def _interleave_by_firm(ranked: list[tuple[int, float]], firm_of: np.ndarray) -> list[tuple[int, float]]:
    """증권사별 순위 목록을 번갈아 합친다. 증권사 순서는 각 증권사 최고 점수 순."""
    groups: dict[str, list[tuple[int, float]]] = {}
    for j, s in ranked:
        groups.setdefault(firm_of[j], []).append((j, s))
    lists = list(groups.values())     # ranked가 점수 순이므로 그룹도 최고 점수 순으로 생긴다
    out = []
    for r in range(max(len(l) for l in lists)):
        out.extend(l[r] for l in lists if r < len(l))
    return out

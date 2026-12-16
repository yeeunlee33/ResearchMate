"""질문 → 분석 보고서 (RAG). 화면·스크립트의 진입점은 answer_question()이다.

흐름
  0. 투자 추천·매매 조언 요청이면 차단(LLM 호출 없음)
  1. 질문 분석(intent.py): 유형, 산업·기간·증권사 조건, 검색 문장 3개
     지원하지 않는 산업이면 안내하고 끝낸다
  2. 검색(collect_chunks): 검색 문장마다 하이브리드 검색 → 결과를 번갈아 합침 → (선택) 재정렬 → 상위 top_n
     증권사 비교·공통 의견·종합 분석은 증권사별로 고르게 모은다
  3. 요청 범위 검증: 요청한 증권사의 자료가 없으면 다른 자료로 대신 답하지 않는다
  4. 보고서 작성: 유형별 구조(answer.py) 또는 종합 분석(report.py)
  5. 출처 목록(증권사·발간일·제목·쪽·원문 주소)과 안내문을 붙인다
자료가 없거나 부족하면 '확인할 수 없음'으로 끝내고 추측하지 않는다.
"""
from __future__ import annotations

from langchain_core.documents import Document

from .. import usage
from . import intent as intent_mod
from .answer import _build_context, _generate_answer
from .llm import get_firm
from .report import (_analyze_consensus, _build_source_context_for_report, _extract_insights,
                     _generate_full_report, _summarize_by_broker, build_disclaimer)

RERANK_CANDIDATES = 20   # 재정렬할 때 모델이 읽는 후보 수(CPU 시간 때문에 제한)

BLOCKED_MESSAGE = (
    "ResearchMate는 투자 추천, 매수·매도 조언, 종목 추천을 제공하지 않습니다.\n\n"
    "증권사 리포트에 근거한 분석 질문으로 바꿔 물어봐 주세요.\n\n"
    "예시:\n- 반도체 업종에 대한 증권사별 관점 차이는?\n- 자동차 업종에서 언급된 리스크 요인을 정리해줘\n"
    "- 최근 HBM 전망은 이전 리포트와 비교해 어떻게 달라졌어?"
)


def _key(d: Document) -> str:
    return d.metadata.get("chunk_id") or d.page_content[:120]


def interleave(results: list[list[Document]]) -> list[Document]:
    """검색 문장별 결과를 번갈아 합치고 중복을 뺀다. [[a1,a2],[b1,b2]] → [a1,b1,a2,b2]
    이어 붙이면 첫 문장 결과가 상위를 거의 다 차지한다."""
    out, seen = [], set()
    for rank in range(max((len(r) for r in results), default=0)):
        for r in results:
            if rank < len(r) and _key(r[rank]) not in seen:
                seen.add(_key(r[rank]))
                out.append(r[rank])
    return out


def select(query: str, docs: list[Document], top_n: int, reranker=None) -> list[Document]:
    if reranker is None or not docs:
        return docs[:top_n]
    cand = docs[:RERANK_CANDIDATES]
    scores = reranker.score(query, [d.page_content for d in cand])
    order = sorted(range(len(cand)), key=lambda i: -scores[i])   # 같은 점수면 검색 순서 유지(sorted는 안정 정렬)
    out = []
    for i in order[:top_n]:
        cand[i].metadata["rerank_score"] = round(float(scores[i]), 4)
        out.append(cand[i])
    return out


def collect_chunks(retriever, it: dict, k_per_query: int = 15, top_n: int = 12, reranker=None) -> list[Document]:
    brokers = it.get("target_brokers") or []
    balanced = it["question_type"] in intent_mod.BALANCED_TYPES or (
        it["question_type"] == "coverage_summary" and len(brokers) >= 2)
    sectors = [it["sector"]] if it.get("sector") else None
    queries = it["search_queries"]
    cand = interleave([retriever.search(q, k=k_per_query, sectors=sectors, period=it.get("target_period"), period_end=it.get("period_end"),
                                        firms=brokers, balanced=balanced) for q in queries])
    combined = " ".join(queries)
    if balanced and len(brokers) >= 2:
        per_firm = max(1, top_n // len(brokers))
        out = []
        for b in brokers:
            firm_docs = [d for d in cand if get_firm(d) == b]
            out += select(combined, firm_docs, per_firm, reranker)
        return out
    return select(combined, cand, top_n, reranker)


def sources_of(docs: list[Document]) -> list[dict]:
    """리포트 단위 출처 목록(화면 표시용). 같은 리포트의 쪽 번호는 모은다."""
    by: dict[str, dict] = {}
    for d in docs:
        m = d.metadata
        rid = m.get("report_id") or m.get("filename")
        s = by.setdefault(rid, {"report_id": rid, "source_firm": m.get("source_firm"), "report_date": m.get("report_date"),
                                "title": m.get("title"), "source_url": m.get("source_url"), "sector": m.get("sector"),
                                "pages": set()})
        if m.get("page_start"):
            s["pages"].update(range(int(m["page_start"]), int(m.get("page_end") or m["page_start"]) + 1))
    out = []
    for s in by.values():
        s["pages"] = sorted(s["pages"])
        out.append(s)
    return sorted(out, key=lambda s: (s["report_date"] or ""), reverse=True)


def _result(question, it, answer, docs, mode):
    return {"question": question, "question_type": it.get("question_type") if it else None,
            "type_label": intent_mod.TYPE_LABELS.get(it.get("question_type"), "") if it else "",
            "intent": it, "answer": answer, "docs": docs, "sources": sources_of(docs), "mode": mode}


def answer_question(retriever, question: str, reranker=None, progress=lambda msg: None, **kw) -> dict:
    """질문 1건에 답한다. LLM 호출의 토큰·비용·시간은 usage에 기록되고 결과의 "usage"에 합계가 붙는다."""
    with usage.run("qa", question) as r:
        res = _answer(retriever, question, reranker=reranker, progress=progress, **kw)
        r.set(mode=res["mode"], detail=res["question_type"])
    res["usage"] = usage.run_summary(r.id)
    return res


def _answer(retriever, question: str, reranker=None, k_per_query: int = 15, top_n: int = 12,
            k_full: int = 20, top_n_full: int = 10, progress=lambda msg: None) -> dict:
    if intent_mod.is_advice_request(question):
        return _result(question, None, BLOCKED_MESSAGE, [], "blocked")

    progress("질문 분석 중")
    it = intent_mod.analyze(question)
    scope_msg = intent_mod.check_scope(it)
    if scope_msg:
        return _result(question, it, scope_msg, [], "out_of_scope")

    is_full = it["question_type"] == "other"
    progress("관련 리포트 검색 중")
    docs = collect_chunks(retriever, it, k_full if is_full else k_per_query, top_n_full if is_full else top_n, reranker)
    if not docs:
        cond = " / ".join(x for x in (it.get("sector"), it.get("target_period"), ", ".join(it["target_brokers"])) if x)
        return _result(question, it, f"조건({cond or '전체'})에 맞는 리포트를 찾을 수 없어 답변을 보류합니다. "
                                     "조건을 넓히거나 리포트 목록에서 등록 현황을 확인해 주세요.", [], "not_found")
    docs, err = intent_mod.filter_requested(docs, it)
    if err:
        return _result(question, it, err, [], "not_found")

    firms = sorted({get_firm(d) for d in docs})
    progress("보고서 작성 중")
    if is_full:
        topic = it.get("topic") or it.get("sector") or question
        summaries = _summarize_by_broker(docs, topic)
        consensus, differences = _analyze_consensus(summaries, topic)
        insights = _extract_insights(summaries, consensus, differences, topic)
        answer = _generate_full_report(topic, summaries, consensus, differences, insights,
                                       _build_source_context_for_report(docs))
        mode = "full_report"
    else:
        answer = _generate_answer(question=question, context=_build_context(docs, it["target_brokers"]),
                                  structure_hint=it["structure_hint"])
        mode = "freeform"
    answer += build_disclaimer(sources=firms, question_type=it["question_type"], mode=mode)
    return _result(question, it, answer, docs, mode)

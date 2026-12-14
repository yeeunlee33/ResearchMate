from langchain_core.documents import Document

from researchmate.analysis import intent, qa


def D(cid, firm, date="2026-11-01", rid=None, p=1):
    return Document(page_content=cid, metadata={"chunk_id": cid, "source_firm": firm, "report_date": date,
                                                "report_id": rid or cid, "title": f"t-{cid}", "page_start": p,
                                                "page_end": p, "source_url": "https://x"})


def test_normalize_intent_defaults():
    it = intent.normalize({"question_type": "???", "industry": "HBM", "target_period": "11월",
                           "target_brokers": ["하나"], "search_queries": []}, "질문")
    assert it["question_type"] == "other" and it["sector"] == "반도체" and it["target_period"] is None
    assert it["target_brokers"] == ["하나증권"] and it["search_queries"] == ["질문"]


def test_scope_and_requested_brokers():
    assert intent.check_scope({"industry": "조선", "sector": None})
    assert intent.check_scope({"industry": "자동차", "sector": "자동차"}) is None
    docs = [D("a", "하나증권"), D("b", "키움증권")]
    kept, err = intent.filter_requested(docs, {"target_brokers": ["하나증권"]})
    assert err is None and [d.metadata["chunk_id"] for d in kept] == ["a"]
    assert intent.filter_requested(docs, {"target_brokers": ["대신증권"]})[1]


def test_interleave_and_rerank_select():
    a = [D("a1", "x"), D("a2", "x")]
    b = [D("b1", "y"), D("a1", "x")]
    assert [d.page_content for d in qa.interleave([a, b])] == ["a1", "b1", "a2"]

    class R:
        def score(self, q, texts):
            return [len(t) if t != "b1" else 99 for t in texts]
    got = qa.select("q", qa.interleave([a, b]), 2, R())
    assert got[0].page_content == "b1" and got[0].metadata["rerank_score"] == 99


def test_collect_balanced_per_firm():
    class Ret:
        def __init__(self):
            self.calls = []

        def search(self, q, **kw):
            self.calls.append(kw)
            return [D(f"{q}-h", "하나증권"), D(f"{q}-k", "키움증권"), D(f"{q}-h2", "하나증권")]
    r = Ret()
    it = {"question_type": "broker_comparison", "target_brokers": ["하나증권", "키움증권"], "sector": "반도체",
          "target_period": None, "search_queries": ["q1", "q2"]}
    got = qa.collect_chunks(r, it, top_n=4)
    assert [d.metadata["source_firm"] for d in got] == ["하나증권", "하나증권", "키움증권", "키움증권"]
    assert r.calls[0]["balanced"] and r.calls[0]["sectors"] == ["반도체"]


def test_sources_group_by_report():
    s = qa.sources_of([D("a", "하나증권", "2026-10-01", rid="R1", p=3), D("b", "하나증권", "2026-10-01", rid="R1", p=5),
                       D("c", "키움증권", "2026-11-01", rid="R2", p=1)])
    assert [x["report_id"] for x in s] == ["R2", "R1"] and s[1]["pages"] == [3, 5]


def test_answer_question_short_circuits(monkeypatch):
    assert qa.answer_question(None, "삼성전자 지금 사야 돼?")["mode"] == "blocked"
    monkeypatch.setattr(intent, "analyze", lambda q: intent.normalize({"industry": "조선"}, q))
    assert qa.answer_question(None, "조선업 전망")["mode"] == "out_of_scope"

    class Empty:
        def search(self, q, **kw):
            return []
    monkeypatch.setattr(intent, "analyze", lambda q: intent.normalize({"industry": "반도체", "question_type": "risk"}, q))
    res = qa.answer_question(Empty(), "반도체 리스크")
    assert res["mode"] == "not_found" and "보류" in res["answer"]


def test_period_only_when_question_names_one():
    def period(q, p):
        return intent.normalize({"target_period": p}, q)["target_period"]
    assert period("최근 메모리 스팟 가격 조정 해석", "2026-12") is None       # '최근'은 기간이 아님
    assert period("요즘 HBM 전망 어때?", "2026") is None
    assert period("2026년 10월 반도체 투자의견 변화", "2026-10") == "2026-10"
    assert period("이번 달 자동차 리포트 정리", "2026-12") == "2026-12"
    assert period("지난달 반도체 의견", "2026-11") == "2026-11"
    assert period("올해 현대차 실적 전망", "2026") == "2026"

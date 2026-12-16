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


def test_period_is_publication_window_not_data_time():
    w = intent.publication_window
    assert w("2027", "2027년 AI 데이터센터 신규 수요는?", today="2026-12") == (None, None)     # 미래 → 발간일 아님
    assert w("2026-11", "11월 기아 친환경차 도매판매는?", today="2026-12") == ("2026-11", "2027-01")  # 11월 실적은 12월 리포트에
    assert w("2026-10", "2026년 10월에 나온 리포트 정리", today="2026-12") == ("2026-10", None)  # 발간을 말하면 그 달만
    assert w("2024", "2024년 상반기 자동차 리포트들은?", today="2026-12") == ("2024", None)        # 과거 연도는 그대로(자료 없음 → 보류)
    assert w(None, "요즘 HBM", today="2026-12") == (None, None)
    assert w("2026-01", "현대차 목표주가는 2026년 1월 이후 어떻게 바뀌었나요?", today="2026-12") == ("2026-01", "2026-12")
    assert w("2026", "2026년부터 나온 리포트", today="2026-12") == ("2026-01", "2026-12")


def test_mask_period_window(monkeypatch):
    import numpy as np
    from researchmate.retrieval.hybrid import HybridRetriever
    r = HybridRetriever.__new__(HybridRetriever)
    r.ids = ["a", "b", "c", "d"]; r.date = ["2026-10-30", "2026-11-05", "2026-12-03", "2027-02-01"]
    r.rid = np.array(r.ids); r.sector = np.array(["자동차"] * 4); r.firm = np.array(["x"] * 4)
    assert r.mask(period="2026-11").tolist() == [False, True, False, False]
    assert r.mask(period="2026-11", period_end="2027-01").tolist() == [False, True, True, False]


def test_period_spans_all_months_compared():
    from researchmate.analysis.intent import publication_window
    q = "유진투자증권 기준으로 현대차의 글로벌 도매 판매는 9월과 11월에 각각 몇 대였고 전년 대비 감소폭은 어떻게 달라졌나요?"
    # LLM이 어느 달을 골라도 9월 판매(10월 발간)와 11월 판매(12월 발간) 리포트가 모두 범위에 든다
    for picked in ("2026-09", "2026-11"):
        assert publication_window(picked, q, today="2026-12") == ("2026-09", "2027-01")
    assert publication_window("2026-10", "10월과 12월에 나온 리포트 비교", today="2026-12") == ("2026-10", "2026-12")


def test_out_of_scope_message_uses_plain_industry_name():
    for raw in ("그 밖의 산업(조선)", "조선", "조선 산업"):
        msg = intent.check_scope({"industry": raw, "sector": None})
        assert msg.startswith("조선 산업은 아직 지원하지 않습니다.")
    assert intent.check_scope({"industry": "반도체", "sector": "반도체"}) is None

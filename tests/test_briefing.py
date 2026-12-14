import json
from types import SimpleNamespace as NS

import pytest

from researchmate import config, db, interests, usage
from researchmate.agent import briefing, tools
from researchmate.ingest import chunk
from researchmate.retrieval.hybrid import HybridRetriever

REPORTS = [  # id, 증권사, 날짜, 제목, [(쪽, 본문)]
    ("old", "하나증권", "2026-10-01", "HBM 점검", [(1, "HBM 공급 부족 지속 가격 상승 전망"), (2, "파운드리 회복")]),
    ("other", "키움증권", "2026-10-20", "메모리 전망", [(1, "HBM 수요 둔화 우려 재고 증가")]),
    ("new", "하나증권", "2026-11-05", "HBM 수요 둔화", [(1, "HBM 수요 둔화 가격 하락 전환"), (3, "관세 영향 제한")]),
    ("future", "삼성증권", "2026-12-01", "HBM 미래", [(1, "HBM 미래 자료")]),
    ("car", "대신증권", "2026-11-06", "완성차 판매", [(1, "완성차 판매 회복 관세")]),
]


@pytest.fixture
def setup(fake_embedder):
    config.CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    texts, metas = [], []
    with db.connect() as con:
        for rid, firm, date, title, chunks in REPORTS:
            db.insert_report(con, id=rid, filename=f"{rid}.pdf", pdf_path=f"{rid}.pdf", source_firm=firm,
                             sector="자동차" if rid == "car" else "반도체", report_date=date, title=title,
                             source_url=f"https://example.com/{rid}", status="indexed")
            with open(chunk.chunks_path(rid), "w", encoding="utf-8") as f:
                for i, (p, t) in enumerate(chunks):
                    f.write(json.dumps({"text": t, "page_start": p, "page_end": p}, ensure_ascii=False) + "\n")
                    texts.append(t)
                    metas.append({"chunk_id": f"{rid}:{i}", "report_id": rid, "source_firm": firm,
                                  "sector": "자동차" if rid == "car" else "반도체", "report_date": date, "title": title,
                                  "page_start": p, "page_end": p, "kw": t.lower()})
    interests.save(keywords=["HBM"])
    return HybridRetriever({"ids": [m["chunk_id"] for m in metas], "documents": texts, "metadatas": metas,
                            "embeddings": fake_embedder.encode(texts)}, fake_embedder)


def ctx_for(retriever, rid="new"):
    with db.connect() as con:
        return tools.Context(db.get_report(con, rid), retriever)


def test_search_sees_only_past_and_excludes_current(setup):
    ctx = ctx_for(setup)
    got = tools.search_reports(ctx, "HBM 수요", k=10)["results"]
    ids = {r["report_id"] for r in got}
    assert "future" not in ids and "new" not in ids and {"old", "other"} <= ids
    assert ctx.pages["old"] == {1, 2} or 1 in ctx.pages["old"]
    with pytest.raises(tools.ToolError):
        tools.get_passages(ctx, "future")
    p = tools.get_passages(ctx, "old", query="파운드리", max_passages=1)
    assert p["passages"][0]["pages"] == [2]


def test_list_new_reports_window(setup):
    got = tools.list_new_reports(ctx_for(setup), days=30)
    assert [r["report_id"] for r in got["reports"]] == ["new", "other"]    # car(11-06)는 아직 발간 전


def test_register_briefing_validates_evidence(setup):
    ctx = ctx_for(setup)
    base = dict(decision="brief", headline="하나증권 HBM 전망 하향", relevance="관심 주제 HBM", changes=["상승→하락"],
                questions=["다른 증권사는?"])
    with pytest.raises(tools.ToolError, match="확인하지 않은"):        # 읽지 않은 리포트를 근거로 쓸 수 없다
        tools.register_briefing(ctx, **base, evidence=[{"report_id": "old", "pages": [1], "point": "이전 전망"}])
    tools.get_passages(ctx, "old", query="HBM", max_passages=1)
    with pytest.raises(tools.ToolError, match="확인하지 않은 쪽"):
        tools.register_briefing(ctx, **base, evidence=[{"report_id": "old", "pages": [7], "point": "x"}])
    with pytest.raises(tools.ToolError, match="reason"):
        tools.register_briefing(ctx, decision="hold")
    tools.register_briefing(ctx, **base, evidence=[{"report_id": "old", "pages": [1], "point": "이전 전망", "quote": "가" * 300},
                                                   {"report_id": "new", "pages": [1], "point": "새 전망"}])
    ev = ctx.result["body"]["evidence"]
    assert ctx.result["status"] == "briefed" and ev[0]["firm"] == "하나증권" and len(ev[0]["quote"]) == 150


def test_precheck_skips_without_llm(setup):
    it = interests.get()
    with db.connect() as con:
        car, new = db.get_report(con, "car"), db.get_report(con, "new")
    assert briefing.precheck(car, it) == (False, "관심 주제와 관련 없음")
    ok, why = briefing.precheck(new, it)
    assert ok and "키워드 'HBM' (제목)" in why
    interests.save(keywords=["HBM"], briefing=False)
    assert briefing.precheck(new, interests.get())[1] == "브리핑 수신 꺼짐"


class FakeModel:
    """정해진 순서로 도구를 호출하는 가짜 모델. 호출마다 사용량을 기록한다."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def __call__(self, purpose, **kw):
        self.calls.append(kw)
        usage.record_call(purpose, kw["model"], 1000, 100)
        step = self.script.pop(0) if self.script else []
        content = [NS(type="tool_use", id=f"t{len(self.calls)}{i}", name=n, input=a) for i, (n, a) in enumerate(step)]
        return NS(content=content or [NS(type="text", text="끝")], stop_reason="tool_use" if content else "end_turn")


def test_brief_report_end_to_end(setup):
    fake = FakeModel([
        [("get_past_briefings", {}), ("search_reports", {"query": "HBM 가격 전망", "firms": ["하나증권"]})],
        [("register_briefing", {"decision": "brief", "headline": "하나증권 HBM 전망 상승→하락", "relevance": "HBM",
                                "changes": ["10월 상승 전망에서 11월 하락 전환"],
                                "evidence": [{"report_id": "old", "pages": [1], "point": "10월 상승"},
                                             {"report_id": "new", "pages": [1], "point": "11월 하락"}],
                                "questions": ["키움증권도 둔화를 말했나?"]})],
    ])
    res = briefing.brief_report("new", setup, create=fake)
    assert res["status"] == "briefed" and res["run_id"]
    assert "system" in fake.calls[0] and fake.calls[0]["tools"] == tools.SCHEMAS
    [b] = briefing.list_briefings()
    assert b["report_id"] == "new" and b["body"]["evidence"][0]["report_id"] == "old"
    assert [s["tool"] for s in briefing.steps(res["run_id"])] == ["get_past_briefings", "search_reports", "register_briefing"]
    assert usage.run_summary(res["run_id"])["calls"] == 2
    # 같은 리포트를 다시 처리해도 반복 생성하지 않는다
    assert briefing.brief_report("new", setup, create=FakeModel([]))["status"] == "skipped"
    # 다음 리포트의 Agent는 이 브리핑을 '과거 브리핑'으로 본다
    with db.connect() as con:
        later = tools.Context(db.get_report(con, "future"), setup)
    assert tools.get_past_briefings(later)["briefings"][0]["headline"] == "하나증권 HBM 전망 상승→하락"


def test_agent_limits_and_hold(setup, monkeypatch):
    monkeypatch.setattr(briefing, "MAX_LOOKUPS", 2)
    fake = FakeModel([[("search_reports", {"query": "HBM"})]] * 4)   # 등록하지 않고 계속 검색
    res = briefing.brief_report("new", setup, create=fake)
    assert res["status"] == "held"
    st = briefing.steps(res["run_id"])
    assert [s["status"] for s in st][:4] == ["ok", "ok", "error", "error"]
    assert len(fake.calls) == 6            # 도구 4턴 + 끝 + 등록 요청 1회


def test_model_error_is_recorded_and_retried(setup):
    def boom(purpose, **kw):
        raise RuntimeError("API 오류")
    assert briefing.brief_report("new", setup, create=boom)["status"] == "error"
    assert "new" in [r["id"] for r, _ in briefing.pending()]      # error는 다시 시도 대상

from types import SimpleNamespace

import pytest
from langchain_core.prompts import ChatPromptTemplate

from researchmate import db, usage
from researchmate.analysis import llm, qa


def test_cost_table():
    assert usage.cost_usd("claude-sonnet-5-5", 1000, 500) == pytest.approx((1000 * 2 + 500 * 10) / 1e6)
    assert usage.cost_usd("claude-opus-5-5", 0, 0, cache_read=1000) == pytest.approx(1000 * 0.20 / 1e6)
    assert usage.cost_usd("claude-haiku-5-5", 200_000, 0) == pytest.approx(200_000 * 0.50 / 1e6)  # 긴 요청 가격
    assert usage.cost_usd("unknown-model", 10, 10) is None


def test_run_groups_calls_and_totals():
    with usage.run("qa", "질문1") as r:
        usage.record_call("fast", "claude-haiku-5-5", 1000, 100, seconds=0.5)
        usage.record_call("strong", "claude-sonnet-5-5", 2000, 500, seconds=3.0)
        r.set(mode="freeform", detail="risk")
    usage.record_call("strong", "claude-sonnet-5-5", 99, 99)          # 작업 밖 호출: 질문 합계에 넣지 않는다
    s = usage.run_summary(r.id)
    assert s["status"] == "ok" and s["mode"] == "freeform" and s["calls"] == 2
    assert s["input_tokens"] == 3000 and s["output_tokens"] == 600
    assert s["cost_usd"] == pytest.approx(usage.cost_usd("claude-haiku-5-5", 1000, 100)
                                          + usage.cost_usd("claude-sonnet-5-5", 2000, 500))
    t = usage.totals(since=usage.today())
    assert t["runs"] == 1 and t["calls"] == 2 and t["avg_cost_usd"] == pytest.approx(s["cost_usd"])


def test_run_records_error():
    with pytest.raises(ValueError):
        with usage.run("qa", "실패 질문") as r:
            raise ValueError("boom")
    s = usage.run_summary(r.id)
    assert s["status"] == "error" and "boom" in s["error"]


def test_claude_call_is_recorded(monkeypatch):
    calls = []

    class FakeMessages:
        def create(self, **kw):
            calls.append(kw)
            return SimpleNamespace(
                model=kw["model"], stop_reason="end_turn", stop_details=None,
                content=[SimpleNamespace(type="text", text="답변")],
                usage=SimpleNamespace(input_tokens=1200, output_tokens=300, cache_read_input_tokens=None,
                                      cache_creation_input_tokens=None, to_dict=lambda: {}))

    fake = SimpleNamespace(messages=FakeMessages(), beta=SimpleNamespace(messages=FakeMessages()))
    monkeypatch.setattr(llm, "_anthropic_client", lambda: fake)
    prompt = ChatPromptTemplate.from_messages([("system", "시스템"), ("human", "{q}")])
    with usage.run("qa", "q") as r:
        out = (prompt | llm._make("claude-haiku-5-5", "low", "fast")).invoke({"q": "질문"})
    assert out.content == "답변"
    assert calls[0]["system"] == "시스템" and calls[0]["messages"] == [{"role": "user", "content": "질문"}]
    with db.connect() as con:
        row = dict(con.execute("SELECT * FROM llm_calls").fetchone())
    assert row["run_id"] == r.id and row["purpose"] == "fast" and row["input_tokens"] == 1200
    assert row["cost_usd"] == pytest.approx(usage.cost_usd("claude-haiku-5-5", 1200, 300))


def test_answer_question_attaches_usage():
    res = qa.answer_question(None, "삼성전자 지금 사야 돼?")
    assert res["mode"] == "blocked" and res["usage"]["calls"] == 0 and res["usage"]["mode"] == "blocked"

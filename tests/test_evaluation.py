import json

import pytest

from researchmate import evaluation as ev
from researchmate.retrieval.hybrid import HybridRetriever

ROWS = [  # (report_id, 증권사, 산업, 날짜, 쪽, 본문)
    ("r1", "하나증권", "반도체", "2026-11-05", 1, "HBM 공급 부족 지속 메모리 가격 상승"),
    ("r1", "하나증권", "반도체", "2026-11-05", 3, "파운드리 가동률 회복"),
    ("r2", "키움증권", "반도체", "2026-11-10", 2, "HBM 수요 둔화 우려 재고 증가"),
    ("r3", "대신증권", "자동차", "2026-11-15", 1, "완성차 판매 회복 관세 부담"),
]


@pytest.fixture
def retriever(fake_embedder):
    texts = [r[5] for r in ROWS]
    metas = [{"chunk_id": f"{r[0]}:{i}", "report_id": r[0], "source_firm": r[1], "sector": r[2], "report_date": r[3],
              "page_start": r[4], "page_end": r[4], "kw": r[5].lower()} for i, r in enumerate(ROWS)]
    return HybridRetriever({"ids": [m["chunk_id"] for m in metas], "documents": texts, "metadatas": metas,
                            "embeddings": fake_embedder.encode(texts)}, fake_embedder)


def write(tmp_path, lines):
    p = tmp_path / "q.jsonl"
    p.write_text("\n".join(json.dumps(x, ensure_ascii=False) if isinstance(x, dict) else x for x in lines),
                 encoding="utf-8")
    return p


def test_load_questions_validates(tmp_path):
    qs = ev.load_questions(write(tmp_path, ["// 주석", {"id": "a", "question": "HBM?", "gold": [{"report_id": "r1"}]},
                                            {"id": "b", "question": "범위 밖", "answerable": False}]))
    assert [q.id for q in qs] == ["a", "b"] and not qs[1].answerable
    for bad in [[{"id": "a", "question": "x"}],                                         # gold 없음
                [{"id": "a", "question": "x", "answerable": False}] * 2,                # id 중복
                ["{not json"]]:
        with pytest.raises(ev.QuestionFileError):
            ev.load_questions(write(tmp_path, bad))


def test_resolve_gold_by_firm_and_date():
    reports = [{"id": "r1", "source_firm": "하나증권", "report_date": "2026-11-05", "title": "HBM 점검"},
               {"id": "r9", "source_firm": "하나증권", "report_date": "2026-11-05", "title": "파운드리"}]
    qs = [ev.Question("a", "x", gold=[ev.Gold(firm="하나", date="2026-11-05", title="HBM")]),
          ev.Question("b", "x", gold=[ev.Gold(firm="하나증권", date="2026-11-05")]),
          ev.Question("c", "x", gold=[ev.Gold(report_id="zz")])]
    problems = ev.resolve_gold(qs, reports)
    assert qs[0].gold[0].report_id == "r1"
    assert len(problems) == 2 and "2건" in problems[0] and "zz" in problems[1]


def test_eval_retrieval_metrics(retriever):
    qs = [ev.Question("a", "HBM 수요 둔화", gold=[ev.Gold(report_id="r2", pages=[2])]),
          ev.Question("b", "완성차 관세", sector="자동차", gold=[ev.Gold(report_id="r3", pages=[9])]),
          ev.Question("c", "파운드리", gold=[ev.Gold(report_id="r3")]),
          ev.Question("d", "범위 밖", answerable=False)]
    rows = {r["id"]: r for r in ev.eval_retrieval(retriever, qs)}
    assert set(rows) == {"a", "b", "c"}                       # 답할 수 없는 질문은 검색 평가에서 뺀다
    assert rows["a"]["rank"] == 1 and rows["a"]["page_hit@5"] is True
    assert rows["b"]["hit@1"] and rows["b"]["page_hit@5"] is False
    assert rows["c"]["rank"] != 1 and rows["c"]["page_hit@5"] is None
    s = ev.summarize_retrieval(list(rows.values()))
    assert s["questions"] == 3 and s["page_questions"] == 2 and 0 < s["mrr"] <= 1


def test_eval_answers_scoring(monkeypatch, retriever):
    from researchmate.analysis import qa
    canned = {
        "HBM 수요": {"mode": "freeform", "question_type": "coverage_summary", "answer": "HBM 수요는 ...",
                   "sources": [{"report_id": "r2", "source_firm": "키움증권", "report_date": "2026-11-10", "pages": [2]}],
                   "usage": {"calls": 2, "cost_usd": 0.02, "seconds": 5.0}},
        "범위 밖": {"mode": "not_found", "question_type": "other", "answer": "자료에서 확인할 수 없습니다.",
                 "sources": [], "usage": {"calls": 1, "cost_usd": 0.001, "seconds": 1.0}},
    }

    def fake(retriever, question, reranker=None, **kw):
        if question == "오류":
            raise RuntimeError("boom")
        return canned[question]
    monkeypatch.setattr(qa, "answer_question", fake)
    qs = [ev.Question("a", "HBM 수요", type="coverage_summary", gold=[ev.Gold(report_id="r2")]),
          ev.Question("b", "범위 밖", answerable=False),
          ev.Question("c", "오류", gold=[ev.Gold(report_id="r1")])]
    rows = ev.eval_answers(retriever, qs, progress=lambda *_: None)
    assert rows[0]["gold_cited"] and rows[0]["type_ok"] and not rows[0]["abstained"]
    assert rows[1]["abstain_ok"] and rows[2]["mode"] == "error"
    s = ev.summarize_answers(rows)
    assert s == {**s, "questions": 3, "errors": 1, "gold_cited_rate": 1.0, "abstain_accuracy": 1.0,
                 "type_accuracy": 1.0, "false_abstain_rate": 0.0, "total_cost_usd": 0.021}


def test_answer_mode_needs_yes(tmp_path, monkeypatch, retriever, capsys):
    monkeypatch.setattr(HybridRetriever, "load", classmethod(lambda cls, embedder=None: retriever))
    called = []
    monkeypatch.setattr(ev, "eval_answers", lambda *a, **k: called.append(1) or [])
    q = write(tmp_path, [{"id": "a", "question": "HBM 수요 둔화", "gold": [{"report_id": "r2"}]}])
    assert ev.main([str(q), "--answer", "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "예상 비용" in out and "--yes" in out and not called
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["retrieval"]["hit@1"] == 1.0 and "answer" not in summary

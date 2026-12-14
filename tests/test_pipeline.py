from researchmate import db
from researchmate.ingest import pipeline
from researchmate.ingest.register import register_pdf

META = dict(source_firm="하나증권", sector="자동차", report_date="2026-11-01", title="t", source_url=None)


def _fake_steps(monkeypatch, fail_index=False, text="본문"):
    calls = []
    monkeypatch.setattr(pipeline.parse_step, "parse", lambda r: calls.append("parse") or {"pages": 3})
    monkeypatch.setattr(pipeline.parse_step, "load", lambda rid: {"texts": [{"text": text}]})
    monkeypatch.setattr(pipeline.clean_step, "clean", lambda con, r, doc: calls.append("clean") or {"blocks": {}, "removed": 0})
    monkeypatch.setattr(pipeline.clean_step, "load", lambda rid: {})
    monkeypatch.setattr(pipeline.chunk_step, "chunk", lambda rid, c: calls.append("chunk") or 5)
    monkeypatch.setattr(pipeline.chunk_step, "load", lambda rid: [{}] * 5)

    def index(rid, chunks):
        calls.append("index")
        if fail_index:
            raise RuntimeError("모델 없음")
        return len(chunks)
    monkeypatch.setattr(pipeline.index_step, "index", index)
    return calls


def test_success_path(monkeypatch, pdf_factory):
    calls = _fake_steps(monkeypatch)
    rid = register_pdf(pdf_factory(), **META).report_id
    assert pipeline.process(rid) == "indexed"
    assert calls == ["parse", "clean", "chunk", "index"]
    with db.connect() as con:
        r = db.get_report(con, rid)
        assert r["status"] == "indexed" and r["n_chunks"] == 5 and r["pages"] == 3
        assert [e["step"] for e in db.recent_events(con)][:4] == ["index", "chunk", "clean", "parse"]


def test_failure_resumes_from_failed_step(monkeypatch, pdf_factory):
    _fake_steps(monkeypatch, fail_index=True)
    rid = register_pdf(pdf_factory(), **META).report_id
    assert pipeline.process(rid) == "failed"
    with db.connect() as con:
        r = db.get_report(con, rid)
    assert r["step"] == "index" and "모델 없음" in r["error"]
    calls = _fake_steps(monkeypatch)
    assert pipeline.process(rid) == "indexed"
    assert calls == ["index"]                       # 실패한 단계부터 이어서


def test_same_content_marked_duplicate(monkeypatch, pdf_factory):
    _fake_steps(monkeypatch, text="같은 본문")
    a = register_pdf(pdf_factory("a"), **META).report_id
    b = register_pdf(pdf_factory("b"), **META).report_id
    assert pipeline.process(a) == "indexed"
    assert pipeline.process(b) == "duplicate"
    with db.connect() as con:
        assert db.get_report(con, b)["duplicate_of"] == a


def test_process_pending_counts(monkeypatch, pdf_factory):
    _fake_steps(monkeypatch)
    register_pdf(pdf_factory("x"), **META)
    out = pipeline.process_pending(log=lambda m: None)
    assert out == {"indexed": 1} and pipeline.pending_ids() == []

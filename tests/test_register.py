import csv

import pytest

from researchmate import config, db
from researchmate.ingest.register import RegistrationError, register_inbox, register_pdf

OK = dict(source_firm="하나", sector="반도체", report_date="2026-11-20", title="반도체 업황 점검",
          source_url="https://example.com/r.pdf")


def test_register_and_dedupe(pdf_factory):
    pdf = pdf_factory()
    r1 = register_pdf(pdf, **OK)
    assert r1.created and r1.report["source_firm"] == "하나증권" and r1.report["status"] == "registered"
    assert (config.REPORTS_DIR / "반도체" / r1.report["filename"]).exists()
    r2 = register_pdf(pdf, **{**OK, "title": "다른 제목"})       # 같은 내용 → 기존 리포트
    assert not r2.created and r2.report_id == r1.report_id
    with db.connect() as con:
        assert len(db.list_reports(con)) == 1


@pytest.mark.parametrize("bad", [
    {"sector": "조선"}, {"report_date": "2026/11/20"}, {"report_date": "2999-01-01"},
    {"title": " "}, {"source_url": "ftp://x"}, {"source_firm": ""},
])
def test_validation(pdf_factory, bad):
    with pytest.raises(RegistrationError):
        register_pdf(pdf_factory(), **{**OK, **bad})


def test_rejects_non_pdf(tmp_path):
    f = tmp_path / "x.pdf"
    f.write_text("not a pdf")
    with pytest.raises(RegistrationError):
        register_pdf(f, **OK)


def test_inbox(pdf_factory):
    config.INBOX_DIR.mkdir(parents=True)
    pdf_factory("가").rename(config.INBOX_DIR / "a.pdf")
    pdf_factory("나").rename(config.INBOX_DIR / "b.pdf")
    with open(config.INBOX_DIR / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "source_firm", "sector", "report_date", "title", "source_url"])
        w.writeheader()
        w.writerow({"file": "a.pdf", **OK})
        w.writerow({"file": "missing.pdf", **OK})
        w.writerow({"file": "b.pdf", **{**OK, "sector": "바이오"}})
    res = dict(register_inbox())
    assert res["a.pdf"] == "등록" and res["b.pdf"].startswith("등록 실패")
    assert (config.INBOX_DIR / "done" / "a.pdf").exists() and (config.INBOX_DIR / "b.pdf").exists()
    rows = list(csv.DictReader(open(config.INBOX_DIR / "manifest.csv", encoding="utf-8-sig")))
    assert [r["file"] for r in rows] == ["missing.pdf", "b.pdf"]   # 등록 못 한 줄만 남는다

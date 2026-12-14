import csv
import os
from datetime import date
from types import SimpleNamespace as NS

import pymupdf
import pytest

from researchmate import config, db
from researchmate.ingest import extract as ex
from researchmate.ingest import register as reg

TODAY = date(2026, 12, 11)


def make(path, pages, created="D:20261122170000+09'00'"):
    d = pymupdf.open()
    for text in pages:
        p = d.new_page()
        y = 72
        for line in text.split("\n"):
            p.insert_text((72, y), line, fontname="korea")
            y += 20
    d.set_metadata({"creationDate": created})
    d.save(str(path))
    return path


def cover(**fields):
    """표지 읽기 결과를 돌려주는 가짜 Haiku."""
    def create(purpose, **kw):
        assert kw["messages"][0]["content"][0]["type"] == "image"
        import json
        return NS(content=[NS(type="text", text="```json\n" + json.dumps(fields, ensure_ascii=False) + "\n```")])
    return create


def test_rules_from_text(tmp_path):
    pdf = make(tmp_path / "a.pdf", ["반도체 2026.11.20\nHBM 수요 점검\nAnalyst 김 abc@hanafn.com", "DRAM 메모리 HBM"])
    e = ex.extract(pdf, use_llm=False, today=TODAY)
    assert (e.source_firm, e.report_date, e.sector) == ("하나증권", "2026-11-20", "반도체")
    assert e.check == ["title"] and e.source["source_firm"] == "글자(이메일)"


def test_cover_fills_image_only_report(tmp_path):
    pdf = make(tmp_path / "b.pdf", ["", "반도체 Investment Summary 메모리", "키움증권 고지문"])
    e = ex.extract(pdf, create=cover(source_firm="키움증권", report_date="2026-11-16",
                                     title="반도체 산업 전망: 봄이 오면", sector="반도체"), today=TODAY)
    assert (e.source_firm, e.report_date, e.title) == ("키움증권", "2026-11-16", "반도체 산업 전망: 봄이 오면")
    assert e.check == [] and e.source["report_date"] == "표지"


def test_missing_date_uses_pdf_date_and_asks(tmp_path):
    pdf = make(tmp_path / "c.pdf", ["반도체 소부장\nSK증권 이동주", "메모리"])
    e = ex.extract(pdf, create=cover(source_firm="SK증권", report_date=None, title="반도체 소부장: AI 실적 랠리"),
                   today=TODAY)
    assert e.report_date == "2026-11-22" and e.check == ["report_date"] and "발간일" in e.notes[0]


def test_disagreement_is_flagged(tmp_path):
    pdf = make(tmp_path / "d.pdf", ["자동차 2026.11.20 완성차 관세\n현대차증권"])
    e = ex.extract(pdf, create=cover(source_firm="현대차증권", report_date="2026-11-21", title="관세"), today=TODAY)
    assert e.sector == "자동차" and e.check == ["report_date"]


def test_cover_failure_falls_back_to_rules(tmp_path):
    def boom(purpose, **kw):
        raise RuntimeError("API")
    pdf = make(tmp_path / "e.pdf", ["반도체 2026.11.20\nAI 메모리 a@kiwoom.com"])
    e = ex.extract(pdf, create=boom, today=TODAY)
    assert e.source_firm == "키움증권" and "title" in e.check and "표지 읽기 실패" in e.notes[0]


def test_scan_inbox_pairs_urls_and_skips_duplicates(tmp_path, monkeypatch):
    inbox = config.INBOX_DIR
    inbox.mkdir(parents=True)
    a = make(inbox / "x1.pdf", ["반도체 2026.11.20\na@hanafn.com\n메모리 점검"])
    b = make(inbox / "x2.pdf", ["반도체 2026.11.21\na@sks.co.kr\nHBM 점검"])
    dup = inbox / "x3.pdf"
    dup.write_bytes(b.read_bytes())
    c = make(inbox / "x4.pdf", ["반도체 소부장\na@sks.co.kr\nDRAM"])            # 발간일 없음
    for i, p in enumerate([a, b, dup, c]):
        os.utime(p, (1_000 + i, 1_000 + i))
    monkeypatch.setattr(ex, "read_cover", lambda pdf, text, create=None: {"title": f"제목 {pdf.stem}"})
    urls = [f"https://example.com/{n}" for n in (1, 2, 2, 4)]
    res = dict(reg.register_inbox(urls=urls))
    assert "중복 다운로드" in res["x3.pdf"] and res["x1.pdf"] == "등록" and res["x2.pdf"] == "등록"
    assert res["x4.pdf"].startswith("확인 필요: 발간일")
    with db.connect() as con:
        got = {r["title"]: (r["source_firm"], r["report_date"], r["source_url"]) for r in db.list_reports(con)}
    assert got == {"제목 x1": ("하나증권", "2026-11-20", "https://example.com/1"),
                   "제목 x2": ("SK증권", "2026-11-21", "https://example.com/2")}
    rows = list(csv.DictReader(open(inbox / "manifest.csv", encoding="utf-8-sig")))
    assert [r["file"] for r in rows] == ["x4.pdf"] and rows[0]["source_url"] == "https://example.com/4"
    # 사람이 발간일을 고치고 check를 비우면 다음 실행에서 등록된다
    rows[0].update(report_date="2026-11-23", check="")
    reg._write_manifest(inbox / "manifest.csv", rows)
    assert dict(reg.register_inbox())["x4.pdf"] == "등록"


def test_url_count_mismatch_is_not_paired(tmp_path, monkeypatch):
    config.INBOX_DIR.mkdir(parents=True)
    make(config.INBOX_DIR / "y.pdf", ["반도체 2026.11.20 a@hanafn.com"])
    monkeypatch.setattr(ex, "read_cover", lambda *a, **k: {"title": "t"})
    res = reg.scan_inbox(urls=["https://a", "https://b"])
    assert "수가 달라" in res[0][1]


def big(path, items):
    """items: [(글씨 크기, y, 글자)] 첫 쪽에 글씨 크기를 달리해 쓴다."""
    d = pymupdf.open()
    p = d.new_page()
    for size, y, text in items:
        p.insert_text((72, y), text, fontname="korea", fontsize=size)
    for i in range(10):
        p.insert_text((72, 500 + i * 14), "본문 메모리 반도체 수요가 견조하다", fontname="korea", fontsize=10)
    d.save(str(path))
    return path


def test_title_is_largest_line_skipping_labels(tmp_path):
    pdf = big(tmp_path / "t.pdf", [(30, 80, "반도체 (Positive)"), (22, 60, "Sector Comment"),
                                   (24, 130, "[반도체] 달라진 공식"), (30, 200, "OVERWEIGHT"),
                                   (12, 170, "2026.11.20")])
    assert ex.find_title(pdf) == "달라진 공식"
    e = ex.extract(pdf, use_llm=False, today=TODAY)
    assert e.title == "달라진 공식" and "title" not in e.check and e.source["title"] == "글자(큰 글씨)"


def test_no_big_line_asks_for_title(tmp_path):
    pdf = big(tmp_path / "n.pdf", [(10, 80, "반도체 소부장"), (10, 100, "Signal:")])
    e = ex.extract(pdf, use_llm=False, today=TODAY)
    assert e.title is None and "title" in e.check


def test_cover_title_wins_over_rule(tmp_path):
    pdf = big(tmp_path / "c.pdf", [(28, 80, "Prolonged Upcycle")])
    e = ex.extract(pdf, create=cover(title="2027 Outlook: Prolonged Upcycle"), today=TODAY)
    assert e.title == "2027 Outlook: Prolonged Upcycle" and e.source["title"] == "표지"


def test_auto_skips_cover_when_rules_find_everything(tmp_path):
    def never(purpose, **kw):
        raise AssertionError("표지 읽기를 호출하면 안 됨")
    pdf = big(tmp_path / "full.pdf", [(28, 80, "달라진 공식"), (12, 120, "2026.12.07 a@ds-sec.co.kr 반도체")])
    pymupdf_doc = pymupdf.open(str(pdf))
    pymupdf_doc.set_metadata({"creationDate": "D:20261206100000+09'00'"})
    pymupdf_doc.saveIncr()
    e = ex.extract(pdf, use_llm="auto", create=never, today=TODAY)
    assert not e.cover_used and e.check == [] and e.report_date == "2026-12-07"


def test_auto_reads_cover_when_title_missing(tmp_path):
    pdf = make(tmp_path / "m.pdf", ["반도체 2026.11.20 a@hanafn.com"], created="D:20261120100000+09'00'")
    e = ex.extract(pdf, use_llm="auto", create=cover(title="HBM 점검"), today=TODAY)
    assert e.cover_used and e.cover_reason == ["제목 없음"] and e.title == "HBM 점검" and e.check == []


def test_suspicious_body_date_uses_cover_date(tmp_path):
    # 본문에 나온 과거 날짜(2025.06.03)를 집었지만 PDF 생성일은 2026-03-05 → 의심해서 표지 날짜 사용
    pdf = big(tmp_path / "ds.pdf", [(28, 80, "토요타 자동직기 공개매수 최종 합의"),
                                    (12, 120, "최초(2025.06.03) 제시 a@ds-sec.co.kr 자동차 완성차")])
    d = pymupdf.open(str(pdf)); d.set_metadata({"creationDate": "D:20260305090000+09'00'"}); d.saveIncr()
    e = ex.extract(pdf, use_llm="auto", create=cover(report_date="2026-03-05"), today=TODAY)
    assert e.cover_used and e.cover_reason[0].startswith("발간일 의심")
    assert e.report_date == "2026-03-05" and e.source["report_date"] == "표지" and "report_date" not in e.check


def test_suspicious_date_without_cover_is_flagged(tmp_path):
    pdf = big(tmp_path / "ds2.pdf", [(28, 80, "토요타 자동직기 공개매수 최종 합의"),
                                     (12, 120, "최초(2025.06.03) 제시 a@ds-sec.co.kr 자동차 완성차")])
    d = pymupdf.open(str(pdf)); d.set_metadata({"creationDate": "D:20260305090000+09'00'"}); d.saveIncr()
    e = ex.extract(pdf, use_llm=False, today=TODAY)
    assert not e.cover_used and "report_date" in e.check and "275일" in " ".join(e.notes)

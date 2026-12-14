from datetime import datetime, timedelta

import pytest

from researchmate import db, interests
from researchmate.interests import Interests


def _report(**kw):
    r = dict(id="r1", sector="반도체", source_firm="하나증권", title="HBM 공급 부족 지속", report_date="2026-11-20",
             registered_at=datetime.now().isoformat(timespec="seconds"))
    r.update(kw)
    return r


def test_save_and_get_roundtrip():
    assert interests.get().empty and interests.get().briefing           # 처음엔 비어 있고 브리핑은 켜짐
    interests.save(["반도체"], ["하나", "키움증권", "하나증권"], ["HBM", " 관세 ", "HBM"], briefing=False)
    it = interests.get()
    assert it.sectors == ["반도체"] and it.firms == ["하나증권", "키움증권"]   # 정식 이름, 중복 제거
    assert it.keywords == ["HBM", "관세"] and it.briefing is False
    interests.save([], [], [])                                                # 다시 저장하면 덮어쓴다
    assert interests.get().empty


@pytest.mark.parametrize("bad", [dict(sectors=["조선"]), dict(keywords=["x" * 31]),
                                 dict(keywords=[f"k{i}" for i in range(21)])])
def test_validation(bad):
    with pytest.raises(ValueError):
        interests.save(**bad)


def test_parse_keywords():
    assert interests.parse_keywords("HBM, 관세\n전기차,, ") == ["HBM", "관세", "전기차"]


def test_match_rules():
    sector_only = Interests(sectors=["반도체"])
    assert interests.match(_report(), sector_only) == ["관심 산업: 반도체"]
    assert interests.match(_report(sector="자동차"), sector_only) == []            # 산업은 필터
    by_firm = Interests(sectors=["반도체"], firms=["하나증권"])
    assert interests.match(_report(), by_firm) == ["관심 증권사: 하나증권"]
    assert interests.match(_report(source_firm="KB증권"), by_firm) == []
    by_kw = Interests(keywords=["hbm", "공급부족", "관세"])                        # 대소문자·띄어쓰기 무시
    assert interests.match(_report(), by_kw) == ["키워드 'hbm' (제목)", "키워드 '공급부족' (제목)"]
    assert interests.match(_report(title="메모리 점검"), by_kw, text="미국 관세 영향") == ["키워드 '관세' (본문)"]
    assert interests.match(_report(), Interests()) == []


def test_is_new():
    now = datetime.now()
    assert interests.is_new(_report(registered_at=(now - timedelta(days=2)).isoformat()), now)
    assert not interests.is_new(_report(registered_at=(now - timedelta(days=30)).isoformat()), now)


def test_matching_reports_uses_indexed_and_body(monkeypatch):
    with db.connect() as con:
        for i, (sec, firm, title, status) in enumerate([
            ("반도체", "하나증권", "HBM 점검", "indexed"),
            ("반도체", "KB증권", "메모리 업황", "indexed"),
            ("자동차", "하나증권", "관세 영향", "indexed"),
            ("반도체", "하나증권", "처리 중 리포트", "parsed"),
        ]):
            db.insert_report(con, id=f"r{i}", filename="f.pdf", pdf_path="p", source_firm=firm, sector=sec,
                             report_date=f"2026-11-{20 - i:02d}", title=title, status=status)
    monkeypatch.setattr(interests, "report_text", lambda rid: "HBM 수요 증가" if rid == "r1" else "")
    ms = interests.matching_reports(Interests(sectors=["반도체"], keywords=["HBM"]))
    assert [(m["id"], m["reasons"]) for m in ms] == [("r0", ["키워드 'HBM' (제목)"]), ("r1", ["키워드 'HBM' (본문)"])]
    assert all(m["new"] for m in ms)

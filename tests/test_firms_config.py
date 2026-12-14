from researchmate.config import normalize_sector
from researchmate.firms import canonical, extract_firms, normalize_firms


def test_extract_firms_full_names_only():
    assert extract_firms("하나증권과 키움증권의 반도체 의견 비교") == ["키움증권", "하나증권"]
    assert extract_firms("하나의 관점에서 SK하이닉스 전망") == []          # 짧은 이름은 질문에서 쓰지 않는다
    assert extract_firms("IM 증권 자동차 리포트") == ["iM증권"]              # 띄어쓰기·대소문자 무시


def test_normalize_firms_accepts_short_names_from_llm():
    assert normalize_firms(["하나", "대신증권", "하나증권"]) == ["하나증권", "대신증권"]
    assert normalize_firms(["어떤증권"]) == ["어떤증권"]


def test_canonical():
    assert canonical(" 한투 ") == "한국투자증권"
    assert canonical("새로운증권") == "새로운증권"


def test_normalize_sector():
    assert normalize_sector("HBM") == "반도체"
    assert normalize_sector("완성차 업종") == "자동차"
    assert normalize_sector("조선") is None
    assert normalize_sector(None) is None

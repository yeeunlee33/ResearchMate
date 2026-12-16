"""질문 분석: 질문 유형 분류 + 검색 조건(산업·기간·증권사) 추출 + 검색 문장 생성. LLM 1회(빠른 모델).

질문 유형
  fact_lookup        사실 확인     : 특정 수치·주장의 출처와 근거
  coverage_summary   리포트 현황   : 어떤 증권사가 언제 어떤 형식으로 다뤘는지
  timeline           시간순 변화   : 투자의견·전망이 어떻게 바뀌었는지(변화가 핵심)
  broker_comparison  증권사 비교   : 증권사 간 관점 차이
  risk               리스크        : 리스크만 단독으로 물을 때
  consensus          공통 의견     : 여러 증권사가 공통으로 강조하는 것
  other              종합 분석     : 모호하거나 여러 의도가 섞인 질문
"""
from __future__ import annotations

import json
import re
from datetime import datetime

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from .. import config
from ..firms import normalize_firms
from .llm import get_firm, llm_fast

QUESTION_TYPES = ("fact_lookup", "coverage_summary", "timeline", "broker_comparison", "risk", "consensus", "other")
TYPE_LABELS = {
    "fact_lookup": "사실 확인", "coverage_summary": "리포트 현황", "timeline": "시간순 변화",
    "broker_comparison": "증권사 비교", "risk": "리스크", "consensus": "공통 의견", "other": "종합 분석",
}
# 증권사별로 고르게 자료를 모아야 하는 유형
BALANCED_TYPES = {"broker_comparison", "consensus", "other"}


def _shot(q: str, a: dict):
    return [HumanMessage(content=q), AIMessage(content=json.dumps(a, ensure_ascii=False))]


_SYSTEM = """당신은 증권사 산업 리포트 검색 전략가입니다. 서비스가 다루는 산업은 반도체와 자동차입니다.
사용자 질문을 분석하여 JSON으로만 응답하세요.

{{
  "question_type": "fact_lookup | coverage_summary | timeline | broker_comparison | risk | consensus | other",
  "target_brokers": ["질문에 나온 증권사, 없으면 빈 배열"],
  "industry": "질문의 산업 이름(예: 반도체, 자동차, 조선), 없으면 null",
  "topic": "산업보다 좁은 회사·제품·이슈(예: HBM, 현대차, 관세), 없으면 null",
  "target_period": "질문에 명시된 발간 기간 YYYY 또는 YYYY-MM, 없으면 null",
  "search_queries": ["검색 문장 3개"],
  "structure_hint": "질문 특성에 맞는 답변 구성 방향 한 문장"
}}

분류 기준
1. fact_lookup: 수치·주장의 출처와 근거를 물음 (근거, 어디서, 출처, 왜 이 수치)
2. coverage_summary: 리포트·의견을 정리·나열 (정리, 현황, 최근 리포트, 누가 뭐라고). 기간이 있어도 '변화'가 없으면 여기
3. timeline: 시간에 따른 변화 (변화, 흐름, 상향, 하향, 전환). 전→후 구조가 필요
4. broker_comparison: 명시적 비교 (차이, 비교, 왜 다르게). 단순 나열은 아님
5. risk: 리스크만 단독으로 물을 때 (리스크, 위험). 전망·분석과 섞이면 other
6. consensus: 공통 의견을 명시적으로 물을 때 (공통, 컨센서스)
7. other: 특정 주제 없이 산업·섹터 전체를 넓게 묻는 종합 분석 (섹터 어때, 업종 전망 종합)
특정 회사·제품·이슈의 영향·해석·전망을 묻는 질문은 other가 아니라 coverage_summary입니다.
애매하면 "coverage_summary".

기간 규칙
- '2026년 10월', '올해', '이번 달', '지난달'처럼 기간이 명시된 경우에만 오늘 날짜 기준 YYYY 또는 YYYY-MM으로 바꾸세요.
- '최근', '요즘', '요새', '최신'은 기간이 아닙니다. target_period는 null로 두세요(가장 최근 리포트부터 검색됨)."""

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _SYSTEM),
    *_shot("삼성전자 내년 영업이익 추정치 근거가 뭐야", {
        "question_type": "fact_lookup", "target_brokers": [], "industry": "반도체", "topic": "삼성전자",
        "target_period": None,
        "search_queries": ["삼성전자 영업이익 추정치 근거", "삼성전자 실적 추정 메모리 가격 가정", "삼성전자 이익 전망 상향 하향 근거"],
        "structure_hint": "수치의 출처 증권사·발간일을 밝히고, 어떤 가정과 데이터로 도출됐는지 원문 흐름대로 재현"}),
    *_shot("2026년 10월 반도체 투자의견 변화 알려줘", {
        "question_type": "timeline", "target_brokers": [], "industry": "반도체", "topic": None,
        "target_period": "2026-10",
        "search_queries": ["반도체 투자의견 변화", "반도체 목표주가 상향 하향", "반도체 업황 시각 전환"],
        "structure_hint": "기간 내 투자의견·목표주가·업황 해석 변화를 시간순으로 정리하고 전환 계기를 분석"}),
    *_shot("하나증권과 키움증권의 자동차 업종 의견 차이를 설명해줘", {
        "question_type": "broker_comparison", "target_brokers": ["하나증권", "키움증권"], "industry": "자동차",
        "topic": None, "target_period": None,
        "search_queries": ["하나증권 자동차 업종 투자의견", "키움증권 자동차 업종 투자의견", "자동차 판매 전망 증권사별 시각"],
        "structure_hint": "두 증권사의 업황 해석·핵심 변수·투자의견 논거를 대조하고 차이의 원인을 분석"}),
    *_shot("자동차 업종에서 언급된 리스크 정리해줘", {
        "question_type": "risk", "target_brokers": [], "industry": "자동차", "topic": None, "target_period": None,
        "search_queries": ["자동차 리스크 요인", "자동차 관세 환율 수요 둔화 리스크", "완성차 실적 하방 요인"],
        "structure_hint": "단기·구조적 리스크로 나누고 발생 조건·영향 방향·증권사별 강조 차이를 정리"}),
    *_shot("HBM에 대해 증권사들이 공통으로 강조하는 게 뭐야", {
        "question_type": "consensus", "target_brokers": [], "industry": "반도체", "topic": "HBM", "target_period": None,
        "search_queries": ["HBM 수요 전망", "HBM 공급 증설 가격", "HBM 증권사 공통 전망"],
        "structure_hint": "여러 증권사가 공통으로 강조하는 논거를 수요·공급·실적 항목별로 정리하고 이견이 남은 영역을 구분"}),
    *_shot("최근 전기차 수요 둔화를 증권사들은 어떻게 해석하고 있어?", {
        "question_type": "coverage_summary", "target_brokers": [], "industry": "자동차", "topic": "전기차 수요",
        "target_period": None,
        "search_queries": ["전기차 수요 둔화 해석", "전기차 판매 감소 원인 전망", "전기차 수요 회복 시점 증권사 의견"],
        "structure_hint": "증권사별 해석을 발간일 순으로 정리하고 일시적·구조적 판단을 구분"}),
    *_shot("미국 관세가 현대차 실적에 미치는 영향은?", {
        "question_type": "coverage_summary", "target_brokers": [], "industry": "자동차", "topic": "관세, 현대차",
        "target_period": None,
        "search_queries": ["미국 관세 현대차 실적 영향", "관세 부담 현대차 영업이익 추정", "현대차 관세 대응 현지 생산"],
        "structure_hint": "영향 경로와 증권사별 추정 규모를 정리하고 근거 수치의 출처를 밝힘"}),
    *_shot("반도체 섹터 어때?", {
        "question_type": "other", "target_brokers": [], "industry": "반도체", "topic": None, "target_period": None,
        "search_queries": ["반도체 업종 투자의견 전망", "반도체 업황 메모리 수요", "반도체 실적 리스크"],
        "structure_hint": "종합 리서치 보고서 — 현황·증권사별 분석·논거·리스크·전망을 모두 포함"}),
    ("human", "오늘 날짜: {today}\n\n질문: {question}"),
])

ADVICE_KEYWORDS = [
    "사야", "팔아야", "매수해야", "매도해야", "지금 투자", "투자하기 좋은", "어디에 투자", "사도 돼", "팔아도 돼",
    "살까", "팔까", "투자해도 돼", "투자해도 괜찮", "추천해줘", "추천 종목", "좋은 종목", "어느 종목", "어떤 종목",
    "종목 추천", "수익 낼 수 있는", "오를 것 같은", "내릴 것 같은",
]


def is_advice_request(question: str) -> bool:
    """투자 추천·매매 조언 요청인지(LLM 없이 단어로 판별)"""
    return any(k in question for k in ADVICE_KEYWORDS)


def _parse(raw: str) -> dict:
    raw = re.sub(r"^```(json)?\s*|\s*```$", "", raw.strip())
    return json.loads(raw)


# 질문에 기간이 명시됐는지(없으면 LLM이 기간을 지어내도 버린다. 예: '최근' → 이번 달)
_PERIOD_WORDS = re.compile(r"\d{2,4}\s*년|\d{1,2}\s*월|\d{4}-\d{2}|[1-4]\s*Q|[1-4]\s*분기|올해|작년|지난해|금년|"
                           r"이번\s*달|지난\s*달|저번\s*달|이달|전월|상반기|하반기")


# 기간이 '리포트가 나온 때'를 가리키는 말. 없으면 질문 속 연·월은 대개 자료가 다루는 때(예: '11월 판매', '2027년 수요')다.
_PUBLICATION_CUE = re.compile(r"발간|나온|발표된|작성|리포트|보고서")
_SINCE = re.compile(r"이후|부터|이래")   # '1월 이후 어떻게 바뀌었나' → 그 달부터 지금까지
_MONTH = re.compile(r"(?<!\d)(\d{1,2})월")
DATA_LAG_MONTHS = 2   # 월별 실적·통계는 보통 다음 달~두 달 뒤 리포트에 실린다


def _add_months(ym: str, n: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7]) - 1 + n
    return f"{y + m // 12:04d}-{m % 12 + 1:02d}"


def publication_window(period: str | None, question: str, today: str | None = None) -> tuple[str | None, str | None]:
    """질문에서 읽은 기간을 리포트 발간 범위로 바꾼다. 반환: (period, period_end)
    - 아직 오지 않은 기간(예: 2027년 수요)은 발간일이 될 수 없으므로 거른다 → (None, None)
    - 월(YYYY-MM)인데 '리포트·발간' 같은 말이 없으면 그 달의 자료가 실린 리포트까지 보도록 DATA_LAG_MONTHS만큼 넓힌다
      (예: '11월 기아 판매' → 11월~1월 발간. 11월 판매 실적은 12월 초 리포트에 나온다)
    - '이후·부터'가 있으면 그 기간부터 지금까지(예: '1월 이후 목표주가 변화')
    - 여러 달을 비교하면(예: '9월과 11월') 가장 이른 달부터 가장 늦은 달(+DATA_LAG_MONTHS)까지"""
    if not period:
        return None, None
    today = today or datetime.now().strftime("%Y-%m")
    if period > today[:len(period)]:
        return None, None
    if _SINCE.search(question):
        return (period if len(period) == 7 else f"{period}-01"), today
    months = sorted({int(m) for m in _MONTH.findall(question) if 1 <= int(m) <= 12})
    if len(period) == 7 and len(months) >= 2:
        # '9월과 11월'처럼 여러 달을 비교하면 LLM이 고른 한 달이 아니라 가장 이른 달~가장 늦은 달 전체를 본다
        first, last = f"{period[:4]}-{months[0]:02d}", f"{period[:4]}-{months[-1]:02d}"
        return first, (last if _PUBLICATION_CUE.search(question) else _add_months(last, DATA_LAG_MONTHS))
    if len(period) == 7 and not _PUBLICATION_CUE.search(question):
        return period, _add_months(period, DATA_LAG_MONTHS)
    return period, None


def normalize(result: dict, question: str) -> dict:
    """LLM 응답을 검사·정리한다. 이상한 값은 안전한 기본값으로."""
    qt = result.get("question_type")
    industry = result.get("industry")
    period = result.get("target_period")
    if not (isinstance(period, str) and re.fullmatch(r"\d{4}(-\d{2})?", period)) or not _PERIOD_WORDS.search(question):
        period = None
    period, period_end = publication_window(period, question)
    queries = [q for q in result.get("search_queries") or [] if isinstance(q, str) and q.strip()][:5]
    return {
        "question_type": qt if qt in QUESTION_TYPES else "other",
        "target_brokers": normalize_firms(result.get("target_brokers") or []),
        "industry": industry if isinstance(industry, str) and industry.strip() else None,
        "sector": config.normalize_sector(industry) if isinstance(industry, str) else None,
        "topic": result.get("topic") if isinstance(result.get("topic"), str) else None,
        "target_period": period,
        "period_end": period_end,
        "search_queries": queries or [question],
        "structure_hint": result.get("structure_hint") or "질문에 맞게 구성",
    }


def analyze(question: str) -> dict:
    today = datetime.now()
    msgs = _PROMPT.invoke({"question": question, "today": today.strftime("%Y-%m-%d")})
    try:
        return normalize(_parse(llm_fast().invoke(msgs).content), question)
    except (json.JSONDecodeError, AttributeError, TypeError):
        return normalize({}, question)


# ── 요청 범위 검증 ────────────────────────────────────────────────────────────
def _label(v: str | None) -> str:
    return re.sub(r"\s+", "", v or "").replace("증권", "").lower()


def check_scope(intent: dict) -> str | None:
    """검색 전 검사: 지원하지 않는 산업을 물으면 안내 문구를 돌려준다."""
    if intent.get("industry") and not intent.get("sector"):
        # LLM이 '그 밖의 산업(조선)'처럼 답해도 '조선'만 쓴다
        name = re.sub(r"^그\s*밖의\s*산업\s*\((.+)\)$", r"\1", intent["industry"].strip())
        name = re.sub(r"\s*산업$", "", name)
        return (f"{name} 산업은 아직 지원하지 않습니다. "
                f"현재 분석 범위는 {', '.join(config.SECTORS)} 산업 리포트입니다.")
    return None


def filter_requested(docs: list[Document], intent: dict) -> tuple[list[Document], str | None]:
    """검색 후 검사: 요청한 증권사의 자료가 하나도 없으면 다른 자료로 대신 답하지 않고 안내한다."""
    brokers = intent.get("target_brokers") or []
    if brokers:
        missing = [b for b in brokers if not any(_label(b) and _label(b) in _label(get_firm(d)) for d in docs)]
        if missing:
            return [], f"요청하신 증권사({', '.join(missing)})의 관련 리포트를 찾을 수 없습니다."
        docs = [d for d in docs if any(_label(b) in _label(get_firm(d)) for b in brokers)]
    return docs, None

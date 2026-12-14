"""증권사 이름 목록과 정규화.

- 질문 속 증권사는 LLM 없이 이름 목록과 글자 일치로 찾는다(무료, 매번 같은 결과).
- '하나', '대신', 'SK', '한화', 'IBK'처럼 짧은 이름은 질문 검색에 쓰지 않는다.
  '하나의', '~대신', 'SK하이닉스', '한화오션', 'IBK기업은행' 같은 일반어·종목명과 겹치기 때문이다.
  LLM이 '증권사'라고 뽑아 준 이름을 정규화할 때만 짧은 이름을 받아 준다.
- 목록에 없는 증권사의 리포트를 등록하면 등록한 이름이 그대로 정식 이름이 된다.
"""
from __future__ import annotations

import re

FIRM_NAMES: dict[str, list[str]] = {
    "DS투자증권": ["DS투자증권", "DS증권"],
    "IBK투자증권": ["IBK투자증권", "IBK증권"],
    "iM증권": ["iM증권", "IM증권", "아이엠증권"],
    "KB증권": ["KB증권", "케이비증권"],
    "NH투자증권": ["NH투자증권", "NH증권"],
    "SK증권": ["SK증권", "에스케이증권"],
    "교보증권": ["교보증권"],
    "대신증권": ["대신증권"],
    "메리츠증권": ["메리츠증권"],
    "미래에셋증권": ["미래에셋증권", "미래에셋대우"],
    "삼성증권": ["삼성증권"],
    "신한투자증권": ["신한투자증권", "신한증권"],
    "유안타증권": ["유안타증권", "유안타"],
    "유진투자증권": ["유진투자증권", "유진증권"],
    "키움증권": ["키움증권"],
    "하나증권": ["하나증권", "하나금융투자"],
    "한국투자증권": ["한국투자증권", "한투증권"],
    "한화투자증권": ["한화투자증권", "한화증권"],
    "현대차증권": ["현대차증권"],
}

_SHORT_NAMES = {
    "DS": "DS투자증권", "IBK": "IBK투자증권", "iM": "iM증권", "KB": "KB증권", "NH": "NH투자증권",
    "SK": "SK증권", "교보": "교보증권", "대신": "대신증권", "메리츠": "메리츠증권", "미래에셋": "미래에셋증권",
    "삼성": "삼성증권", "신한": "신한투자증권", "유진": "유진투자증권", "키움": "키움증권", "하나": "하나증권",
    "한국투자": "한국투자증권", "한투": "한국투자증권", "한화": "한화투자증권", "현대차": "현대차증권",
}


def _key(name: str) -> str:
    return "".join(name.split()).lower()


_ALIASES = {_key(a): canon for canon, names in FIRM_NAMES.items() for a in names}
_ALIASES.update({_key(c): c for c in FIRM_NAMES})
_LLM_ALIASES = {**_ALIASES, **{_key(a): c for a, c in _SHORT_NAMES.items()}}
_PATTERNS = [(canon, re.compile("|".join(re.escape(_key(a)) for a in sorted(names, key=len, reverse=True))))
             for canon, names in FIRM_NAMES.items()]


def canonical(name: str) -> str:
    """등록 입력의 증권사 이름 → 정식 이름(모르는 이름은 앞뒤 공백만 정리해 그대로)."""
    return _LLM_ALIASES.get(_key(name), name.strip())


def extract_firms(query: str) -> list[str]:
    """질문에 나온 증권사 정식 이름 목록(나온 순서와 무관, 목록 순)."""
    q = _key(query)
    return [canon for canon, pat in _PATTERNS if pat.search(q)]


def normalize_firms(names: list[str]) -> list[str]:
    """LLM이 뽑은 증권사 이름들을 정식 이름으로(중복 제거). 모르는 이름은 그대로 둔다."""
    out: list[str] = []
    for n in names or []:
        c = _LLM_ALIASES.get(_key(n), n.strip())
        if c and c not in out:
            out.append(c)
    return out


def all_aliases() -> list[str]:
    """형태소 분석기 사용자 사전에 넣을 이름(정식 이름 + 긴 별칭)."""
    return sorted({a for names in FIRM_NAMES.values() for a in names} | set(FIRM_NAMES))

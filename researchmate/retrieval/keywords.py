"""키워드 검색(BM25)용 한국어 토큰.

- 숫자·한 글자 토큰을 남긴다. 표 질문은 '3M', '1Q26', 'PER', '4월' 같은 짧은 값이 단서인 경우가 많다.
- 금융 불용어를 따로 두지 않는다. '매출', '영업', '대비'는 표의 행·열 이름이고, 흔한 말의 가중치는 IDF가 낮춘다.
- 증권사 이름을 사용자 사전에 넣는다('키움증권'이 '키우+ㅁ+증권'으로 잘리지 않게).
- 영문은 소문자로 맞춘다('PER'과 'per').
버리는 것: 조사(J*), 어미(E*), 문장부호, 지정사·일부 접미사(VCP, XSV, XSA).
"""
from __future__ import annotations

import re

from ..firms import all_aliases

_DROP_PREFIX = ("J", "E")
_KEEP_S = {"SN", "SL", "SH", "SW"}   # 숫자, 영문, 한자, 특수기호(%, ₩ 등)
_DROP = {"VCP", "XSV", "XSA"}

_kiwi = None


def get_kiwi():
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi = Kiwi()
        for a in all_aliases():
            if not re.search(r"[a-z]", a):
                _kiwi.add_user_word(a, "NNP")
    return _kiwi


def _keep(t) -> bool:
    tag = t.tag
    if tag.startswith(_DROP_PREFIX) or tag in _DROP:
        return False
    if tag.startswith("S") and tag not in _KEEP_S:
        return False
    return True


def tokenize(texts: list[str]) -> list[list[str]]:
    return [[t.form.lower() for t in ts if _keep(t)] for ts in get_kiwi().tokenize(texts)]


class BM25Index:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi
        self.empty = not docs_tokens or not any(docs_tokens)
        self.bm25 = None if self.empty else BM25Okapi(docs_tokens, k1=k1, b=b)

    def scores(self, query_tokens: list[str]):
        import numpy as np
        if self.bm25 is None:
            return np.zeros(0)
        return self.bm25.get_scores(query_tokens)

"""화면 표시용 텍스트 처리."""
from __future__ import annotations

import re

_BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")


def bold_html(text: str) -> str:
    """LLM 답변의 **굵게**를 <strong>으로 바꾼다.

    마크다운은 닫는 ** 앞이 괄호·% 같은 문장부호이고 바로 뒤에 한글이 붙으면
    (예: '**33.1만대(-5.9%)**였다') 굵게 처리하지 않아 별표가 그대로 보인다.
    본문의 '<'는 이스케이프해 답변 속 HTML은 글자로만 보이게 한다.
    결과는 st.markdown(..., unsafe_allow_html=True)로 그린다.
    """
    text = (text or "").replace("<", "&lt;")
    return "\n".join(_BOLD.sub(r"<strong>\1</strong>", line) for line in text.split("\n"))

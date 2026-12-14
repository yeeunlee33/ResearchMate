"""청킹 단계: 정제된 블록 → 검색 단위(청크). 문서 구조를 따라 자른다.

규칙
  1. 제목(heading)이 나오면 지금까지 모은 문단을 청크로 내보낸다. 단, 모은 글이 MIN_CHARS 미만이면 이어 붙인다
     (Docling은 그래프 제목도 heading으로 분류해, 제목마다 끊으면 아주 짧은 청크가 많이 생긴다).
  2. 문단·차트는 같은 청크에 MAX_CHARS까지 합친다. 한 블록이 더 길면 문장 경계로 나눈다.
  3. 표는 따로 청크로 만든다(캡션 + 표 + 출처). 바로 앞에 모아 둔 글이 제목뿐이면 표 청크 앞에 붙인다.
     MAX_CHARS를 넘는 마크다운 표는 행 단위로 나누고 머리줄을 반복한다.
  4. 청크 앞에 문맥 머리말 [증권사 | 발간일 | 제목 | 섹션 | 표/그림]을 붙여 임베딩한다.
     표 조각에는 증권사·회사 이름이 없어, 질문의 '하나증권 …' 같은 단서와 맞출 글자가 없기 때문이다.
  5. 청크마다 쪽 범위를 남겨 출처 표시에 쓴다.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .. import config

MAX_CHARS = 800
MIN_CHARS = 200
SENT_END = re.compile(r"(?<=[다요음임됨함]\.)\s+|(?<=[.!?])\s+(?=[가-힣A-Z\[(\-•·])")
META = ("report_id", "source_firm", "sector", "report_date", "title", "source_url", "filename")


def render(b: dict) -> str:
    """블록을 글자로: 캡션 + 본문 + 출처"""
    return "\n".join(x for x in (b.get("caption", ""), b["text"], b.get("source", "")) if x)


def split_long_text(text: str, max_chars: int) -> list[str]:
    parts, cur = [], ""
    for s in SENT_END.split(text):
        while len(s) > max_chars:
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(s[:max_chars])
            s = s[max_chars:]
        if cur and len(cur) + 1 + len(s) > max_chars:
            parts.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}" if cur else s
    if cur:
        parts.append(cur)
    return parts


def split_table(b: dict, max_chars: int) -> list[str]:
    cap, src = b.get("caption", ""), b.get("source", "")
    lines = b["text"].split("\n")
    is_md = len(lines) >= 2 and lines[0].startswith("|") and lines[1].startswith("|-")
    head = lines[:2] if is_md else []
    body = lines[2:] if is_md else lines
    if len(render(b)) <= max_chars:
        return [render(b)]
    fixed = len(cap) + len(src) + sum(len(h) + 1 for h in head) + 2
    budget = max(max_chars - fixed, 200)
    pieces, cur = [], []
    for ln in body:
        while len(ln) > budget:
            if cur:
                pieces.append(cur)
                cur = []
            pieces.append([ln[:budget]])
            ln = ln[budget:]
        if cur and sum(len(x) + 1 for x in cur) + len(ln) > budget:
            pieces.append(cur)
            cur = []
        cur.append(ln)
    if cur:
        pieces.append(cur)
    n = len(pieces)
    out = []
    for i, p in enumerate(pieces, 1):
        tag = f" ({i}/{n})" if n > 1 else ""
        title = cap + tag if cap else (f"(표 {i}/{n})" if n > 1 else "")
        out.append("\n".join(x for x in ([title] + head + p + [src]) if x))
    return out


def header(r: dict, section: str, caption: str = "") -> str:
    parts = [r.get("source_firm") or "", r.get("report_date") or "", (r.get("title") or "").strip()]
    if section:
        parts.append(f"섹션: {section}")
    if caption:
        parts.append(f"표/그림: {caption}")
    return "[" + " | ".join(p for p in parts if p) + "]"


def chunk_report(r: dict, max_chars: int = MAX_CHARS) -> list[dict]:
    """정제된 리포트 1건 → 청크 dict 목록"""
    chunks: list[dict] = []
    buf, buf_pages, buf_types, buf_section = [], [], [], ""

    def emit(text, pages, types, section, caption=""):
        if not text.strip():
            return
        body = text.strip()
        pages = [p for p in pages if p is not None]
        chunks.append({"text": f"{header(r, section, caption)}\n{body}", "body": body,
                       "page_start": min(pages) if pages else None, "page_end": max(pages) if pages else None,
                       "block_types": ",".join(sorted(set(types))), "section": section or ""})

    def flush():
        nonlocal buf, buf_pages, buf_types
        if buf and any(t != "heading" for t in buf_types):
            emit("\n".join(buf), buf_pages, buf_types, buf_section)
            buf, buf_pages, buf_types = [], [], []

    for b in r["blocks"]:
        t, txt = b["type"], render(b)
        if t == "heading":
            if sum(len(x) for x in buf) >= MIN_CHARS:
                flush()
            if not buf:
                buf_section = b["section"] or txt
            buf.append(txt)
            buf_pages.append(b["page"])
            buf_types.append(t)
        elif t == "table":
            flush()
            lead, lead_pages = "\n".join(buf), buf_pages
            buf, buf_pages, buf_types = [], [], []
            pieces = split_table(b, max_chars - len(lead) - 1 if lead else max_chars)
            for k, p in enumerate(pieces):
                emit(f"{lead}\n{p}" if lead and k == 0 else p, [b["page"]] + (lead_pages if k == 0 else []),
                     ["table"] + (["heading"] if lead and k == 0 else []), b["section"], b.get("caption", ""))
        else:  # text, chart
            if not buf:
                buf_section = b["section"]
            for p in (split_long_text(txt, max_chars) if len(txt) > max_chars else [txt]):
                if buf and sum(len(x) + 1 for x in buf) + len(p) > max_chars:
                    flush()
                    buf_section = b["section"]
                buf.append(p)
                buf_pages.append(b["page"])
                buf_types.append(t)
    flush()
    if buf:  # 리포트 끝에 제목만 남은 경우
        emit("\n".join(buf), buf_pages, buf_types, buf_section)

    meta = {"report_id": r["id"], **{k: r.get(k) for k in META if k != "report_id"}}
    return [{"chunk_id": f"{r['id']}:{i}", "chunk_index": i, "total_chunks": len(chunks), **meta, **c}
            for i, c in enumerate(chunks)]


def chunks_path(report_id: str) -> Path:
    return config.CHUNKS_DIR / f"{report_id}.jsonl"


def chunk(report_id: str, cleaned: dict) -> int:
    cs = chunk_report(cleaned)
    config.CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    with open(chunks_path(report_id), "w", encoding="utf-8") as f:
        for c in cs:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return len(cs)


def load(report_id: str) -> list[dict]:
    with open(chunks_path(report_id), encoding="utf-8") as f:
        return [json.loads(l) for l in f]

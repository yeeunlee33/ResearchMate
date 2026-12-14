"""리포트 정보 자동 추출: PDF에서 증권사·산업·발간일·제목을 찾아 등록 입력을 미리 채운다.

순서
  1. 글자 규칙(무료): PDF 글자에서
     - 증권사: 애널리스트 이메일 도메인(@hanafn.com → 하나증권) → 첫 두 쪽 → 마지막 쪽(고지문) → 본문 전체에 가장 많이 나온 증권사 이름
     - 발간일: 첫 쪽(없으면 둘째 쪽)의 첫 날짜(2026.11.24 / 2026년 11월 20일 / 2026-11-24)
     - 산업: 반도체·자동차 관련어 빈도
     - 제목: 첫 쪽 위쪽 절반에서 글씨가 가장 큰 줄. 업종명·투자의견·"Sector Comment" 같은 꼬리표 줄은 뺀다
       (표지가 그림이라 글자가 없으면 찾지 못한다)
  2. 표지 이미지 읽기(유료, 건당 약 $0.0005): 첫 쪽을 그림으로 만들어 Claude Haiku에 보내 제목과 표지 정보를 읽는다.
     기본(RM_COVER_LLM=auto)은 글자 규칙이 어떤 칸을 못 찾았거나, 찾은 발간일이 PDF 생성일과 7일 넘게 달라
     본문 속 다른 날짜를 집은 것으로 의심될 때만 호출한다. always=항상, never=호출하지 않음.
     표지가 그림이라 글자가 없는 리포트(예: 키움증권 산업분석)도 표지의 날짜·제목을 읽을 수 있다.
  3. 합치기: 글자 규칙과 표지 읽기가 다르거나, 어디에도 없어서 추정한 칸은 '확인 필요'로 표시한다.
     발간일을 끝내 찾지 못하면 PDF 생성일을 추정값으로 넣고 확인 필요로 표시한다(예: SK증권 연간전망).
원문 주소는 PDF 안에 없으므로 추출하지 않는다.

  uv run python -m researchmate.ingest.extract a.pdf b.pdf        # 추출 결과만 보기
"""
from __future__ import annotations

import base64
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .. import config
from ..firms import FIRM_NAMES, canonical, extract_firms

FIELDS = ("source_firm", "sector", "report_date", "title")
LABELS = {"source_firm": "증권사", "sector": "산업", "report_date": "발간일", "title": "제목"}

# 애널리스트 이메일 도메인 → 증권사
EMAIL_DOMAINS = {
    "hanafn": "하나증권", "sks.co.kr": "SK증권", "imfnsec": "iM증권", "hanwha": "한화투자증권",
    "eugenefn": "유진투자증권", "meritz": "메리츠증권", "kiwoom": "키움증권", "ds-sec": "DS투자증권",
    "dssec": "DS투자증권", "yuanta": "유안타증권", "kbfg": "KB증권", "kbsec": "KB증권", "nhqv": "NH투자증권",
    "miraeasset": "미래에셋증권", "shinhan": "신한투자증권", "koreainvestment": "한국투자증권",
    "truefriend": "한국투자증권", "daishin": "대신증권", "kyobo": "교보증권", "ibks": "IBK투자증권",
    "hmsec": "현대차증권", "samsungpop": "삼성증권",
}
DATE_RE = re.compile(r"(20\d{2})\s*(?:[./-]|년)\s*(\d{1,2})\s*(?:[./-]|월)\s*(\d{1,2})(?!\d)")
EMAIL_RE = re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)")
SECTOR_WORDS = {s: [a for a, n in config.SECTOR_ALIASES.items() if n == s and len(a) > 1] for s in config.SECTORS}
COVER_DPI = 110


@dataclass
class Extracted:
    source_firm: str | None = None
    sector: str | None = None
    report_date: str | None = None
    title: str | None = None
    source: dict[str, str] = field(default_factory=dict)    # 칸별 근거: 글자 / 표지 / 파일 정보
    check: list[str] = field(default_factory=list)          # 사람이 확인해야 할 칸
    notes: list[str] = field(default_factory=list)
    cover_used: bool = False                                # 표지 읽기(LLM)를 호출했는지
    cover_reason: list[str] = field(default_factory=list)   # 호출한 이유(글자 규칙이 못 찾았거나 의심스러운 칸)

    def values(self) -> dict:
        return {k: getattr(self, k) or "" for k in FIELDS}

    def check_labels(self) -> str:
        return ", ".join(LABELS[k] for k in self.check)


# ── 1. 글자 규칙 ──────────────────────────────────────────────────────────────
def page_texts(pdf: Path) -> tuple[list[str], dict]:
    import pymupdf
    with pymupdf.open(pdf) as d:
        return [p.get_text() for p in d], dict(d.metadata or {})


def find_date(text: str, today: date | None = None) -> str | None:
    today = today or date.today()
    for y, m, d in DATE_RE.findall(text):
        try:
            v = date(int(y), int(m), int(d))
        except ValueError:
            continue
        if date(2000, 1, 1) <= v <= today:
            return v.isoformat()
    return None


def find_firm(pages: list[str]) -> tuple[str | None, str]:
    head = "\n".join(pages[:2])
    for dom in EMAIL_RE.findall("\n".join(pages)):
        for key, firm in EMAIL_DOMAINS.items():
            if key in dom.lower():
                return firm, "이메일"
    for where, text in (("첫 쪽", head), ("고지문", "\n".join(pages[-2:])), ("본문", "\n".join(pages))):
        counts = Counter(f for f in extract_firms(text))
        if counts:
            # 이름이 여러 개면 많이 나온 것(다른 증권사를 인용하는 경우가 있어서)
            key = re.sub(r"\s", "", text)
            return max(counts, key=lambda f: sum(key.count(a) for a in FIRM_NAMES[f])), where
    return None, ""


def find_sector(text: str) -> str | None:
    t = re.sub(r"\s", "", text)
    counts = {s: sum(t.count(w) for w in ws) for s, ws in SECTOR_WORDS.items()}
    best = max(counts, key=counts.get)
    return best if counts[best] else None


RATINGS = r"positive|negative|neutral|overweight|underweight|marketweight|buy|hold|sell|비중확대|비중축소|중립"
# 제목이 아닌 꼬리표 줄: 리포트 종류(Sector Comment, 반도체 업종 Update, Strategy Idea 등)
LABEL_RE = re.compile(r"(comment|update|idea|news|weekly|summary|industry|in-depth|signal|key|step|리포트|산업분석)\s*:?$", re.I)
# 업종명·투자의견만으로 된 줄(반도체 / 반도체 (Positive) / [반도체] / 반도체/장비 / OVERWEIGHT)
SECTOR_TOKENS = {a for a in config.SECTOR_ALIASES} | set(config.SECTORS) | {
    "소부장", "업종", "산업", "장비", "디스플레이", "부품", "소재", "it", "전기전자",
    "2차전지", "이차전지", "배터리", "모빌리티", "타이어"}


def _is_label(t: str) -> bool:
    if LABEL_RE.search(t) and len(t) <= 25:
        return True
    toks = [w for w in re.split(r"[\s\[\]()/|·,:]+", t.lower()) if w]
    return all(w in SECTOR_TOKENS or re.fullmatch(RATINGS, w) for w in toks)


def _line_text(line: dict) -> str:
    """글자 위치로 줄을 만든다. 띄어쓰기를 공백 문자 대신 글자 사이 간격으로 표현한 PDF도 있다("지금알아야할모든소부장")."""
    out, prev = [], None
    for sp in line["spans"]:
        for ch in sp["chars"]:
            x0, x1 = ch["bbox"][0], ch["bbox"][2]
            if prev is not None and ch["c"] != " " and out and out[-1] != " " and x0 - prev > sp["size"] * 0.25:
                out.append(" ")
            out.append(ch["c"])
            prev = x1
    return "".join(out)


def find_title(pdf: Path) -> str | None:
    """첫 쪽 위쪽 절반에서 글씨가 가장 큰 줄(같으면 위에 있는 줄). 본문 글씨보다 충분히 커야 제목으로 본다."""
    import pymupdf
    with pymupdf.open(pdf) as d:
        page = d[0]
        lines = []
        for b in page.get_text("rawdict")["blocks"]:
            for l in b.get("lines", []):
                t = " ".join(_line_text(l).split())
                if t:
                    lines.append((max(s["size"] for s in l["spans"]), l["bbox"][1], t))
        half = page.rect.height * 0.5
    if not lines:
        return None
    sizes = sorted(sz for sz, _, _ in lines)
    body = sizes[len(sizes) // 2]
    cands = []
    for sz, y, t in lines:
        t = re.sub(r"^\[[^\]]{1,20}\]\s*", "", t).strip()     # "[반도체/디스플레이] Prolonged Upcycle"
        if (y > half or sz < body * 1.25 or len(t) < 4 or _is_label(t) or DATE_RE.search(t)
                or "@" in t or "www." in t.lower()):
            continue
        cands.append((-sz, y, t))
    return min(cands)[2] if cands else None


def _pdf_date(meta: dict) -> str | None:
    m = re.match(r"D:(\d{4})(\d{2})(\d{2})", meta.get("creationDate") or "")
    return f"{m[1]}-{m[2]}-{m[3]}" if m else None


# ── 2. 표지 읽기(Claude Haiku) ────────────────────────────────────────────────
COVER_PROMPT = """증권사 산업 리포트의 첫 쪽입니다(이미지와, 있으면 추출된 글자). 표지에 적힌 정보만 JSON으로 답하세요.
{"source_firm": 증권사 이름 또는 null, "report_date": "YYYY-MM-DD" 또는 null, "title": 리포트 제목, "sector": "반도체" | "자동차" | null}
- title: 리포트의 대표 제목. 업종명·시리즈명과 부제가 함께 있으면 "반도체 산업 전망: 봄이 오면"처럼 ": "로 잇는다. 애널리스트 이름·투자의견은 넣지 않는다.
- report_date: 표지에 날짜가 보일 때만. 보이지 않으면 null(추측 금지).
- JSON 외의 말은 쓰지 않는다.

추출된 글자:
"""


def render_cover(pdf: Path) -> bytes:
    import pymupdf
    with pymupdf.open(pdf) as d:
        return d[0].get_pixmap(dpi=COVER_DPI).tobytes("png")


def read_cover(pdf: Path, first_page_text: str, create=None) -> dict:
    """표지 이미지를 Haiku로 읽는다. 실패하면 빈 dict."""
    from ..analysis.llm import claude_create
    from .. import usage
    create = create or claude_create
    img = base64.standard_b64encode(render_cover(pdf)).decode()
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}},
               {"type": "text", "text": COVER_PROMPT + (" ".join(first_page_text.split())[:1500] or "(없음)")}]
    with usage.run("extract", Path(pdf).name):
        resp = create("extract", model=config.LLM_FAST, max_tokens=1000, output_config={"effort": "low"},
                      messages=[{"role": "user", "content": content}])
    text = "".join(b.text for b in resp.content if b.type == "text")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    return d if isinstance(d, dict) else {}


# ── 3. 합치기 ─────────────────────────────────────────────────────────────────
DATE_DOUBT_DAYS = 7   # 글자 날짜가 PDF 생성일과 이보다 많이 다르면 본문 속 다른 날짜를 집은 것으로 의심한다


def _gap(a: str | None, b: str | None) -> int | None:
    return abs((date.fromisoformat(a) - date.fromisoformat(b)).days) if a and b else None


def extract(pdf: Path, use_llm: bool | str | None = None, create=None, today: date | None = None) -> Extracted:
    """use_llm: "auto"(글자 규칙이 못 찾았거나 의심스러울 때만 표지 읽기) / "always" / "never",
    True=always, False=never, None=설정값(RM_COVER_LLM, 기본 auto)."""
    pdf = Path(pdf)
    mode = {True: "always", False: "never", None: config.COVER_LLM}.get(use_llm, use_llm)
    pages, meta = page_texts(pdf)
    if not pages:
        return Extracted(check=list(FIELDS), notes=["쪽이 없는 PDF"])
    head = "\n".join(pages[:2])
    e = Extracted()

    # 1. 글자 규칙(무료)
    firm, firm_where = find_firm(pages)
    rule_date = find_date(pages[0], today) or (find_date(pages[1], today) if len(pages) > 1 else None)
    rule_sector = find_sector(head)
    rule_title = find_title(pdf)
    pdf_date = _pdf_date(meta)
    gap = _gap(rule_date, pdf_date)
    date_doubt = gap is not None and gap > DATE_DOUBT_DAYS

    # 2. 표지 읽기(유료)는 글자 규칙이 못 찾았거나 의심스러운 칸이 있을 때만
    needs = [label for label, bad in [("증권사 없음", not firm), ("발간일 없음", not rule_date),
                                      (f"발간일 의심(PDF 생성일과 {gap}일 차이)", date_doubt),
                                      ("산업 없음", not rule_sector), ("제목 없음", not rule_title)] if bad]
    cover: dict = {}
    if mode == "always" or (mode == "auto" and needs):
        e.cover_reason = needs or ["항상 읽기 설정"]
        try:
            cover = read_cover(pdf, pages[0], create)
            e.cover_used = True
            e.notes.append(f"표지 읽기(Haiku) 사용 — {', '.join(e.cover_reason)}")
        except Exception as ex:  # noqa: BLE001 — 표지 읽기가 실패해도 글자 규칙 결과는 쓴다
            e.notes.append(f"표지 읽기 실패: {type(ex).__name__}")
    c_firm = canonical(cover["source_firm"]) if cover.get("source_firm") else None
    c_date = find_date(str(cover.get("report_date") or ""), today)
    c_title = str(cover.get("title") or "").strip() or None
    c_sector = config.normalize_sector(cover.get("sector")) if cover.get("sector") else None
    c_sector = c_sector if c_sector in config.SECTORS else None

    # 3. 합치기
    # 증권사: 이메일·본문 규칙 우선, 없으면 표지
    if firm:
        e.source_firm, e.source["source_firm"] = firm, f"글자({firm_where})"
        if c_firm and c_firm != firm:
            e.check.append("source_firm")
            e.notes.append(f"증권사: 글자 {firm} / 표지 {c_firm}")
    elif c_firm:
        e.source_firm, e.source["source_firm"] = c_firm, "표지"
    else:
        e.check.append("source_firm")

    # 발간일: 첫 쪽 글자 → 표지 → PDF 생성일(추정). 글자 날짜가 생성일과 크게 다르면 표지 날짜를 우선한다
    if rule_date and not date_doubt:
        e.report_date, e.source["report_date"] = rule_date, "글자"
        if c_date and c_date != rule_date:
            e.check.append("report_date")
            e.notes.append(f"발간일: 글자 {rule_date} / 표지 {c_date}")
    elif rule_date:   # 의심
        if c_date and (_gap(c_date, pdf_date) or 0) <= DATE_DOUBT_DAYS:
            e.report_date, e.source["report_date"] = c_date, "표지"
            e.notes.append(f"글자에서 찾은 {rule_date}는 본문 속 날짜로 보여 표지 날짜를 사용")
        else:
            e.report_date, e.source["report_date"] = rule_date, "글자(의심)"
            e.check.append("report_date")
            e.notes.append(f"발간일 {rule_date}가 PDF 생성일 {pdf_date}과 {gap}일 차이 — 확인 필요"
                           + (f"(표지 {c_date})" if c_date else ""))
    elif c_date:
        e.report_date, e.source["report_date"] = c_date, "표지"
    else:
        e.report_date, e.source["report_date"] = pdf_date, "PDF 생성일(추정)"
        e.check.append("report_date")
        e.notes.append("문서에 발간일이 없음 — 게시 페이지에서 확인 필요")

    # 산업: 글자 빈도 → 표지
    e.sector = rule_sector or c_sector
    e.source["sector"] = "글자" if rule_sector else ("표지" if c_sector else "")
    if not e.sector:
        e.check.append("sector")

    # 제목: 표지 읽기 → 첫 쪽의 가장 큰 글씨 줄 → 없으면 확인 필요
    if c_title:
        e.title, e.source["title"] = c_title, "표지"
    elif rule_title:
        e.title, e.source["title"] = rule_title, "글자(큰 글씨)"
    else:
        e.check.append("title")
        e.notes.append("제목을 글자로 찾지 못함(표지가 그림) — 직접 입력 필요")
    return e


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    for p in argv if argv is not None else sys.argv[1:]:
        e = extract(Path(p))
        print(f"\n{p}")
        for k in FIELDS:
            mark = "  ← 확인 필요" if k in e.check else ""
            print(f"  {LABELS[k]}: {getattr(e, k)}  [{e.source.get(k, '')}]{mark}")
        for n in e.notes:
            print(f"  · {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

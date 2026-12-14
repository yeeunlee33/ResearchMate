"""관심 주제 설정: 관심 주제(기업·제품·이슈 키워드)를 중심으로, 관심 증권사·산업 범위(선택)와 브리핑 수신 여부.
리포트가 관심 주제에 맞는지 판단한다. 서비스 산업이 2개뿐이라 산업은 범위를 좁히는 보조 조건이다.

맞음 판단(match)
  - 산업 범위를 골랐다면 리포트의 산업이 그 안에 있어야 한다(필터)
  - 키워드가 제목·본문에 나오거나, 관심 증권사의 리포트이면 관심 리포트
  - 키워드·증권사 없이 산업 범위만 골랐다면 그 산업의 리포트 전체
돌려주는 이유(reasons)는 화면과 이후 Agent 브리핑에서 "왜 이 리포트를 보여주는지"로 쓴다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from . import config, db
from .firms import canonical

MAX_KEYWORDS = 20
MAX_KEYWORD_LEN = 30
NEW_DAYS = 7          # 등록 후 이 기간 안이면 '새 리포트'


@dataclass
class Interests:
    sectors: list[str] = field(default_factory=list)
    firms: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    briefing: bool = True

    @property
    def empty(self) -> bool:
        return not (self.sectors or self.firms or self.keywords)


def _dedup(xs) -> list[str]:
    out: list[str] = []
    for x in xs:
        if x and x not in out:
            out.append(x)
    return out


def parse_keywords(text: str) -> list[str]:
    """쉼표·줄바꿈으로 구분한 키워드 입력 → 목록."""
    return [k.strip() for k in text.replace("\n", ",").split(",") if k.strip()]


def clean(sectors=(), firms=(), keywords=()) -> Interests:
    """입력값 정리: 지원하지 않는 산업은 오류, 증권사는 정식 이름, 키워드는 길이·개수 제한."""
    secs = []
    for s in sectors:
        n = config.normalize_sector(s)
        if n not in config.SECTORS:
            raise ValueError(f"지원하지 않는 산업입니다: {s} (지원: {', '.join(config.SECTORS)})")
        secs.append(n)
    kws = _dedup(k.strip() for k in keywords if k and k.strip())
    if len(kws) > MAX_KEYWORDS:
        raise ValueError(f"키워드는 {MAX_KEYWORDS}개까지 등록할 수 있습니다.")
    if any(len(k) > MAX_KEYWORD_LEN for k in kws):
        raise ValueError(f"키워드는 {MAX_KEYWORD_LEN}자 이내로 입력하세요.")
    return Interests(_dedup(secs), _dedup(canonical(f) for f in firms if f and f.strip()), kws)


def get(user_id: str = "default") -> Interests:
    with db.connect() as con:
        rows = con.execute("SELECT kind, value FROM interests WHERE user_id = ? ORDER BY rowid",
                           (user_id,)).fetchall()
        st = con.execute("SELECT briefing_enabled FROM interest_settings WHERE user_id = ?", (user_id,)).fetchone()
    it = Interests(briefing=bool(st["briefing_enabled"]) if st else True)
    for r in rows:
        {"sector": it.sectors, "firm": it.firms, "keyword": it.keywords}[r["kind"]].append(r["value"])
    return it


def save(sectors=(), firms=(), keywords=(), briefing: bool = True, user_id: str = "default") -> Interests:
    it = clean(sectors, firms, keywords)
    it.briefing = bool(briefing)
    with db.connect() as con:
        con.execute("DELETE FROM interests WHERE user_id = ?", (user_id,))
        con.executemany("INSERT INTO interests (user_id, kind, value) VALUES (?, ?, ?)",
                        [(user_id, "sector", v) for v in it.sectors] + [(user_id, "firm", v) for v in it.firms]
                        + [(user_id, "keyword", v) for v in it.keywords])
        con.execute("INSERT INTO interest_settings (user_id, briefing_enabled, updated_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(user_id) DO UPDATE SET briefing_enabled = excluded.briefing_enabled, "
                    "updated_at = excluded.updated_at", (user_id, int(it.briefing), db.now()))
    return it


def _norm(s: str) -> str:
    return "".join(s.split()).lower()


def report_text(report_id: str) -> str:
    """색인된 리포트 본문(청크 합). 없으면 빈 문자열."""
    from .ingest import chunk
    try:
        return "\n".join(c.get("text", "") for c in chunk.load(report_id))
    except (FileNotFoundError, ValueError):
        return ""


def match(report: dict, it: Interests, text: str | None = None) -> list[str]:
    """리포트가 관심 분야에 맞으면 이유 목록, 아니면 빈 목록. text가 없으면 제목에서만 키워드를 찾는다."""
    if it.empty:
        return []
    if it.sectors and report.get("sector") not in it.sectors:
        return []
    reasons: list[str] = []
    if report.get("source_firm") in it.firms:
        reasons.append(f"관심 증권사: {report['source_firm']}")
    title, body = _norm(report.get("title") or ""), _norm(text or "")
    for k in it.keywords:
        nk = _norm(k)
        if nk in title:
            reasons.append(f"키워드 '{k}' (제목)")
        elif body and nk in body:
            reasons.append(f"키워드 '{k}' (본문)")
    if not reasons and not (it.firms or it.keywords):
        reasons.append(f"관심 산업: {report['sector']}")
    return reasons


def is_new(report: dict, now: datetime | None = None) -> bool:
    try:
        t = datetime.fromisoformat(report["registered_at"])
    except (KeyError, TypeError, ValueError):
        return False
    return (now or datetime.now()) - t <= timedelta(days=NEW_DAYS)


def matching_reports(it: Interests | None = None, limit: int | None = None) -> list[dict]:
    """검색 가능한(indexed) 리포트 중 관심 분야에 맞는 것, 발간일 최신순. 각 항목에 reasons, new를 붙인다."""
    it = it or get()
    if it.empty:
        return []
    with db.connect() as con:
        rs = db.list_reports(con, status="indexed")
    out = []
    for r in rs:
        if it.sectors and r["sector"] not in it.sectors:
            continue
        text = None
        if it.keywords and not all(_norm(k) in _norm(r["title"]) for k in it.keywords):
            text = report_text(r["id"])
        reasons = match(r, it, text)
        if reasons:
            out.append({**r, "reasons": reasons, "new": is_new(r)})
            if limit and len(out) >= limit:
                break
    return out

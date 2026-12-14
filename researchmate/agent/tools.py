"""Agent 도구 6개. 기획서의 도구 목록과 1:1로 대응한다.

  list_new_reports     신규 리포트 목록 조회
  search_reports       산업·증권사·기간 조건의 리포트 검색
  get_passages         원문 근거 구간 조회
  get_past_briefings   과거 분석 및 브리핑 조회
  save_analysis        분석 결과 저장
  register_briefing    서비스 내부 브리핑 등록 (마지막에 한 번 호출, Agent 실행을 끝낸다)

모든 도구는 '지금 처리 중인 리포트의 발간일'까지의 자료만 본다. 발간일 순서로 다시 등록하는 시연·평가에서
Agent가 아직 나오지 않은 리포트를 보지 못하게 하기 위해서다.
도구 결과는 JSON 문자열이다. 입력이 잘못되면 ToolError를 던지고, Agent에는 오류 결과로 전달된다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .. import config, db

SNIPPET_CHARS = 700
PASSAGE_CHARS = 1500
QUOTE_CHARS = 150
DECISIONS = ("brief", "no_change", "hold")


class ToolError(ValueError):
    pass


@dataclass
class Context:
    """Agent 실행 1회의 상태: 대상 리포트, 사용자, 검색기, 지금까지 본 리포트."""
    report: dict
    retriever: object
    user_id: str = "default"
    run_id: int | None = None
    seen: set[str] = field(default_factory=set)        # 도구 결과로 본 리포트 id(근거로 쓸 수 있는 것)
    pages: dict[str, set[int]] = field(default_factory=dict)
    result: dict | None = None                         # register_briefing이 채운다

    @property
    def until(self) -> str:
        return self.report["report_date"]

    def see(self, report_id: str, page_start=None, page_end=None) -> None:
        self.seen.add(report_id)
        if page_start:
            self.pages.setdefault(report_id, set()).update(range(int(page_start), int(page_end or page_start) + 1))


# ── 공통 ──────────────────────────────────────────────────────────────────────
def _meta(r: dict) -> dict:
    return {"report_id": r["id"], "firm": r["source_firm"], "sector": r["sector"], "date": r["report_date"],
            "title": r["title"]}


def _date(v, name) -> str | None:
    if not v:
        return None
    try:
        return datetime.strptime(str(v)[:10], "%Y-%m-%d").date().isoformat()
    except ValueError:
        raise ToolError(f"{name}는 YYYY-MM-DD 형식이어야 합니다: {v}") from None


def _sectors(v) -> list[str] | None:
    if not v:
        return None
    out = []
    for s in v:
        n = config.normalize_sector(s)
        if n not in config.SECTORS:
            raise ToolError(f"지원하지 않는 산업입니다: {s} (지원: {', '.join(config.SECTORS)})")
        out.append(n)
    return out


def _firms(v) -> list[str] | None:
    if not v:
        return None
    from ..firms import canonical
    return [canonical(f) for f in v]


# ── 1. 신규 리포트 목록 조회 ──────────────────────────────────────────────────
def list_new_reports(ctx: Context, days: int = 14) -> dict:
    days = max(1, min(int(days), 90))
    start = (datetime.fromisoformat(ctx.until) - timedelta(days=days)).date().isoformat()
    with db.connect() as con:
        rows = con.execute(
            "SELECT r.*, b.status AS briefing FROM reports r LEFT JOIN briefings b "
            "ON b.report_id = r.id AND b.user_id = ? WHERE r.status = 'indexed' "
            "AND r.report_date BETWEEN ? AND ? ORDER BY r.report_date DESC", (ctx.user_id, start, ctx.until)).fetchall()
    out = []
    for r in map(dict, rows):
        ctx.seen.add(r["id"])
        out.append({**_meta(r), "current": r["id"] == ctx.report["id"], "briefing": r["briefing"]})
    return {"from": start, "until": ctx.until, "reports": out}


# ── 2. 리포트 검색 ────────────────────────────────────────────────────────────
def search_reports(ctx: Context, query: str, sectors=None, firms=None, date_from=None, date_to=None,
                   include_current: bool = False, k: int = 8) -> dict:
    if not str(query or "").strip():
        raise ToolError("query가 비어 있습니다.")
    k = max(1, min(int(k), 15))
    date_from, date_to = _date(date_from, "date_from"), _date(date_to, "date_to")
    until = min(date_to or ctx.until, ctx.until)
    docs = ctx.retriever.search(query, k=k * 3, sectors=_sectors(sectors), firms=_firms(firms), until=until,
                                exclude_reports=None if include_current else [ctx.report["id"]])
    if date_from:
        docs = [d for d in docs if d.metadata.get("report_date", "") >= date_from]
    out = []
    for d in docs[:k]:
        m = d.metadata
        ctx.see(m["report_id"], m.get("page_start"), m.get("page_end"))
        out.append({"report_id": m["report_id"], "firm": m.get("source_firm"), "date": m.get("report_date"),
                    "title": m.get("title"), "pages": _pages(m), "text": d.page_content[:SNIPPET_CHARS]})
    return {"until": until, "results": out}


def _pages(m) -> list[int]:
    if not m.get("page_start"):
        return []
    return list(range(int(m["page_start"]), int(m.get("page_end") or m["page_start"]) + 1))


# ── 3. 원문 근거 구간 조회 ────────────────────────────────────────────────────
def get_passages(ctx: Context, report_id: str, query: str | None = None, max_passages: int = 6) -> dict:
    from ..ingest import chunk
    with db.connect() as con:
        r = db.get_report(con, report_id)
    if r is None or r["status"] != "indexed":
        raise ToolError(f"검색 가능한 리포트가 아닙니다: {report_id}")
    if r["report_date"] > ctx.until:
        raise ToolError(f"현재 리포트 발간일({ctx.until}) 이후 자료는 볼 수 없습니다.")
    chunks = chunk.load(report_id)
    max_passages = max(1, min(int(max_passages), 10))
    if query:
        words = {w for w in _words(query) if len(w) > 1}
        scored = sorted(enumerate(chunks), key=lambda ic: (-sum(w in _norm(ic[1].get("text", "")) for w in words), ic[0]))
        chunks = [c for _, c in sorted(scored[:max_passages], key=lambda ic: ic[0])]
    else:
        chunks = chunks[:max_passages]
    out = []
    for c in chunks:
        ctx.see(report_id, c.get("page_start"), c.get("page_end"))
        out.append({"pages": _pages(c), "text": c.get("text", "")[:PASSAGE_CHARS]})
    return {**_meta(r), "passages": out}


def _norm(s: str) -> str:
    return "".join(s.split()).lower()


def _words(s: str) -> list[str]:
    return [_norm(w) for w in s.replace(",", " ").split()]


# ── 4. 과거 분석 및 브리핑 조회 ───────────────────────────────────────────────
def get_past_briefings(ctx: Context, keyword: str | None = None, firm: str | None = None, limit: int = 5) -> dict:
    limit = max(1, min(int(limit), 10))
    q = ("SELECT b.*, r.source_firm, r.report_date, r.title FROM briefings b JOIN reports r ON r.id = b.report_id "
         "WHERE b.user_id = ? AND b.status IN ('briefed', 'no_change') AND b.report_id != ? AND r.report_date <= ?")
    args: list = [ctx.user_id, ctx.report["id"], ctx.until]
    if firm:
        from ..firms import canonical
        q += " AND r.source_firm = ?"
        args.append(canonical(firm))
    if keyword:
        q += " AND (b.headline LIKE ? OR b.body LIKE ? OR r.title LIKE ?)"
        args += [f"%{keyword}%"] * 3
    q += " ORDER BY r.report_date DESC, b.id DESC LIMIT ?"
    nq = ("SELECT n.*, r.source_firm, r.report_date FROM analysis_notes n LEFT JOIN reports r ON r.id = n.report_id "
          "WHERE (r.report_date IS NULL OR r.report_date <= ?) AND COALESCE(n.report_id, '') != ?")
    nargs: list = [ctx.until, ctx.report["id"]]
    if keyword:
        nq += " AND (n.topic LIKE ? OR n.note LIKE ?)"
        nargs += [f"%{keyword}%"] * 2
    nq += " ORDER BY n.id DESC LIMIT ?"
    with db.connect() as con:
        bs = [dict(x) for x in con.execute(q, (*args, limit))]
        ns = [dict(x) for x in con.execute(nq, (*nargs, limit))]
    briefings = []
    for b in bs:
        body = json.loads(b["body"] or "{}")
        briefings.append({"report_id": b["report_id"], "firm": b["source_firm"], "date": b["report_date"],
                          "title": b["title"], "status": b["status"], "headline": b["headline"],
                          "changes": body.get("changes", []), "briefed_at": b["created_at"]})
    notes = [{"report_id": n["report_id"], "firm": n["source_firm"], "date": n["report_date"], "topic": n["topic"],
              "note": n["note"]} for n in ns]
    return {"briefings": briefings, "analysis_notes": notes}


# ── 5. 분석 결과 저장 ─────────────────────────────────────────────────────────
def save_analysis(ctx: Context, topic: str, note: str) -> dict:
    note = str(note or "").strip()
    if not note:
        raise ToolError("note가 비어 있습니다.")
    with db.connect() as con:
        cur = con.execute("INSERT INTO analysis_notes (run_id, report_id, topic, note, created_at) VALUES (?, ?, ?, ?, ?)",
                          (ctx.run_id, ctx.report["id"], str(topic or "")[:100], note[:2000], db.now()))
    return {"saved": True, "id": cur.lastrowid}


# ── 6. 브리핑 등록 ────────────────────────────────────────────────────────────
def register_briefing(ctx: Context, decision: str, reason: str = "", headline: str = "", relevance: str = "",
                      changes=None, evidence=None, unverified=None, questions=None) -> dict:
    if decision not in DECISIONS:
        raise ToolError(f"decision은 {', '.join(DECISIONS)} 중 하나여야 합니다.")
    changes, unverified, questions = (_strs(x) for x in (changes, unverified, questions))
    evidence = list(evidence or [])
    if decision == "brief":
        missing = [n for n, v in [("headline", headline), ("relevance", relevance), ("changes", changes),
                                  ("evidence", evidence), ("questions", questions)] if not v]
        if missing:
            raise ToolError("brief에는 다음 항목이 필요합니다: " + ", ".join(missing))
    elif not str(reason).strip():
        raise ToolError(f"{decision}에는 reason(안내하지 않거나 보류하는 이유)이 필요합니다.")
    ev = [_check_evidence(ctx, e) for e in evidence]
    ctx.result = {"status": "briefed" if decision == "brief" else decision, "headline": headline.strip(),
                  "relevance": relevance.strip(), "reason": str(reason).strip(),
                  "body": {"changes": changes, "evidence": ev, "unverified": unverified, "questions": questions[:5]}}
    return {"registered": True, "status": ctx.result["status"]}


def _strs(v) -> list[str]:
    if isinstance(v, str):
        v = [v]
    return [str(x).strip() for x in (v or []) if str(x).strip()]


def _check_evidence(ctx: Context, e) -> dict:
    """근거는 실제로 읽은 리포트·쪽이어야 한다(모델이 지어낸 출처를 막는다)."""
    if not isinstance(e, dict) or not e.get("report_id"):
        raise ToolError("evidence 항목에는 report_id가 필요합니다.")
    rid = e["report_id"]
    if rid != ctx.report["id"] and rid not in ctx.seen:
        raise ToolError(f"도구 결과로 확인하지 않은 리포트입니다: {rid}. search_reports나 get_passages로 먼저 확인하세요.")
    pages = sorted({int(p) for p in e.get("pages") or []})
    known = ctx.pages.get(rid)
    if known and pages and not set(pages) <= known:
        raise ToolError(f"{rid}에서 확인한 쪽은 {sorted(known)}입니다. 확인하지 않은 쪽: {sorted(set(pages) - known)}")
    with db.connect() as con:
        r = db.get_report(con, rid)
    if r is None:
        raise ToolError(f"없는 리포트입니다: {rid}")
    return {**_meta(r), "pages": pages, "source_url": r.get("source_url"),
            "quote": str(e.get("quote") or "").strip()[:QUOTE_CHARS], "point": str(e.get("point") or "").strip()}


# ── 도구 정의(Anthropic tools 형식) ───────────────────────────────────────────
_STR_LIST = {"type": "array", "items": {"type": "string"}}
SCHEMAS = [
    {"name": "list_new_reports",
     "description": "현재 리포트 발간일 기준 최근 N일 동안 발간된 검색 가능 리포트 목록과 각 리포트의 브리핑 상태를 돌려준다. "
                    "같은 시기에 다른 증권사가 같은 주제를 다뤘는지 확인할 때 쓴다.",
     "input_schema": {"type": "object", "properties": {"days": {"type": "integer", "description": "기본 14, 최대 90"}},
                      "additionalProperties": False}},
    {"name": "search_reports",
     "description": "리포트 본문을 의미+키워드 검색한다. 산업·증권사·기간으로 좁힐 수 있다. 현재 리포트 발간일 이후 자료와 "
                    "현재 리포트 자체는 기본적으로 제외된다. 같은 증권사의 과거 의견이나 다른 증권사의 의견을 찾을 때 쓴다.",
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "찾을 내용(예: 'DRAM 계약 가격 전망')"},
         "sectors": {**_STR_LIST, "description": "반도체 / 자동차"},
         "firms": {**_STR_LIST, "description": "증권사 이름"},
         "date_from": {"type": "string", "description": "YYYY-MM-DD"},
         "date_to": {"type": "string", "description": "YYYY-MM-DD (현재 리포트 발간일을 넘을 수 없음)"},
         "include_current": {"type": "boolean", "description": "현재 리포트도 검색할지(기본 false)"},
         "k": {"type": "integer", "description": "결과 수(기본 8, 최대 15)"}},
         "required": ["query"], "additionalProperties": False}},
    {"name": "get_passages",
     "description": "리포트 한 건의 원문 구간(쪽 번호 포함)을 돌려준다. query를 주면 관련 구간을 우선한다. "
                    "검색 결과의 짧은 발췌만으로 판단하기 어려울 때 근거를 확인하는 데 쓴다.",
     "input_schema": {"type": "object", "properties": {
         "report_id": {"type": "string"}, "query": {"type": "string"},
         "max_passages": {"type": "integer", "description": "기본 6, 최대 10"}},
         "required": ["report_id"], "additionalProperties": False}},
    {"name": "get_past_briefings",
     "description": "이전에 사용자에게 보낸 브리핑과 저장된 분석 결과를 돌려준다. 이미 안내한 내용을 반복하지 않도록 "
                    "브리핑을 등록하기 전에 확인한다.",
     "input_schema": {"type": "object", "properties": {
         "keyword": {"type": "string"}, "firm": {"type": "string"},
         "limit": {"type": "integer", "description": "기본 5, 최대 10"}}, "additionalProperties": False}},
    {"name": "save_analysis",
     "description": "이번 분석에서 확인한 사실(예: 'DS투자증권은 4월 DRAM 계약가 상승 지속 전망 유지')을 저장한다. "
                    "다음 리포트를 분석할 때 get_past_briefings로 다시 볼 수 있다.",
     "input_schema": {"type": "object", "properties": {"topic": {"type": "string"}, "note": {"type": "string"}},
                      "required": ["topic", "note"], "additionalProperties": False}},
    {"name": "register_briefing",
     "description": "분석을 마치고 결과를 등록한다. 반드시 마지막에 한 번 호출한다. "
                    "decision: brief(사용자에게 안내할 의미 있는 변화·의견 차이가 있음), "
                    "no_change(관련은 있지만 기존 자료·브리핑과 비교해 새로 알릴 내용이 없음), "
                    "hold(근거가 부족하거나 확인되지 않아 판단 보류). "
                    "evidence에는 도구 결과로 실제 확인한 리포트와 쪽만 넣는다.",
     "input_schema": {"type": "object", "properties": {
         "decision": {"type": "string", "enum": list(DECISIONS)},
         "reason": {"type": "string", "description": "no_change·hold의 이유(brief면 생략 가능)"},
         "headline": {"type": "string", "description": "한 줄 요약(40자 내외)"},
         "relevance": {"type": "string", "description": "사용자 관심 주제와 어떤 관련이 있는지"},
         "changes": {**_STR_LIST, "description": "기존 자료와 비교해 달라진 점·증권사 간 차이(각 항목 한두 문장)"},
         "evidence": {"type": "array", "items": {"type": "object", "properties": {
             "report_id": {"type": "string"}, "pages": {"type": "array", "items": {"type": "integer"}},
             "quote": {"type": "string", "description": "원문 짧은 인용(150자 이내)"},
             "point": {"type": "string", "description": "이 근거가 뒷받침하는 내용"}},
             "required": ["report_id", "pages", "point"], "additionalProperties": False}},
         "unverified": {**_STR_LIST, "description": "확인되지 않았거나 자료가 부족한 부분"},
         "questions": {**_STR_LIST, "description": "사용자가 이어서 물어볼 만한 분석 질문 2~4개"}},
         "required": ["decision"], "additionalProperties": False}},
]

FUNCTIONS = {"list_new_reports": list_new_reports, "search_reports": search_reports, "get_passages": get_passages,
             "get_past_briefings": get_past_briefings, "save_analysis": save_analysis,
             "register_briefing": register_briefing}
LOOKUP_TOOLS = {"list_new_reports", "search_reports", "get_passages", "get_past_briefings"}   # 호출 한도 대상


def call(ctx: Context, name: str, args: dict) -> dict:
    fn = FUNCTIONS.get(name)
    if fn is None:
        raise ToolError(f"없는 도구입니다: {name}")
    try:
        return fn(ctx, **(args or {}))
    except TypeError as e:
        raise ToolError(f"{name} 입력 오류: {e}") from None

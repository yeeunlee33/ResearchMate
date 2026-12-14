"""SQLite: 리포트 메타데이터, 처리 상태, 처리 로그, 반복 문장 집계.

처리 상태(status)
  registered → parsed → cleaned → chunked → indexed   (정상)
  failed     : 어느 단계에서 실패. error에 원인, step에 실패 단계. 다시 처리하면 그 단계부터 이어서 한다.
  duplicate  : 내용이 같은 PDF가 이미 등록됨(duplicate_of)
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import config

STEPS = ("parse", "clean", "chunk", "index")
DONE_STATUS = {"parse": "parsed", "clean": "cleaned", "chunk": "chunked", "index": "indexed"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id            TEXT PRIMARY KEY,           -- PDF 내용 해시(앞 16자리)
    filename      TEXT NOT NULL,              -- 저장된 PDF 파일 이름
    pdf_path      TEXT NOT NULL,
    source_firm   TEXT NOT NULL,
    sector        TEXT NOT NULL,
    report_date   TEXT NOT NULL,              -- YYYY-MM-DD (발간일)
    title         TEXT NOT NULL,
    source_url    TEXT,                       -- 원문 주소(화면에서는 이 링크로 안내)
    pages         INTEGER,
    status        TEXT NOT NULL DEFAULT 'registered',
    step          TEXT,                       -- 마지막으로 시도한 단계
    error         TEXT,
    n_chunks      INTEGER,
    content_hash  TEXT,                       -- 파싱된 본문 해시(파일은 달라도 내용이 같은 리포트 판별)
    duplicate_of  TEXT,
    registered_at TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reports_status ON reports(status);
CREATE INDEX IF NOT EXISTS idx_reports_sector_date ON reports(sector, report_date);

CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id  TEXT,
    step       TEXT NOT NULL,
    status     TEXT NOT NULL,                 -- ok | error | info
    message    TEXT,
    seconds    REAL,
    created_at TEXT NOT NULL
);

-- 법적 고지 판별용: 문장 키가 몇 개 리포트에 나왔는지
CREATE TABLE IF NOT EXISTS sentence_reports (
    key       TEXT NOT NULL,
    report_id TEXT NOT NULL,
    PRIMARY KEY (key, report_id)
);

-- API 사용량: 작업 1건(질문 답변, 이후 Agent 브리핑 등)과 그 안의 LLM 호출들
CREATE TABLE IF NOT EXISTS runs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    kind       TEXT NOT NULL,                 -- qa | briefing ...
    label      TEXT,                          -- 질문 등
    mode       TEXT,                          -- freeform | full_report | blocked | not_found ...
    detail     TEXT,                          -- 질문 유형 등
    status     TEXT NOT NULL DEFAULT 'running',  -- running | ok | error
    error      TEXT,
    seconds    REAL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at);

CREATE TABLE IF NOT EXISTS llm_calls (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id             INTEGER,               -- runs.id (작업 밖에서 호출되면 NULL)
    purpose            TEXT,                  -- fast(질문 분석) | strong(답변·보고서 작성)
    model              TEXT NOT NULL,
    input_tokens       INTEGER NOT NULL DEFAULT 0,
    output_tokens      INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens  INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd           REAL,                  -- 가격표에 없는 모델이면 NULL
    seconds            REAL,
    status             TEXT NOT NULL,         -- ok | error
    error              TEXT,
    created_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_run ON llm_calls(run_id);

-- 관심 설정: 관심 산업·증권사·주제 키워드. 지금은 사용자 1명('default'), 나중에 여러 명으로 늘릴 수 있게 user_id를 둔다
CREATE TABLE IF NOT EXISTS interests (
    user_id TEXT NOT NULL DEFAULT 'default',
    kind    TEXT NOT NULL,                    -- sector | firm | keyword
    value   TEXT NOT NULL,
    PRIMARY KEY (user_id, kind, value)
);
CREATE TABLE IF NOT EXISTS interest_settings (
    user_id          TEXT PRIMARY KEY,
    briefing_enabled INTEGER NOT NULL DEFAULT 1,  -- 관심 분야 새 리포트 브리핑 받기
    updated_at       TEXT NOT NULL
);

-- Agent 브리핑: 사용자·리포트마다 1건(같은 리포트를 다시 처리해도 반복 생성하지 않음)
CREATE TABLE IF NOT EXISTS briefings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT NOT NULL DEFAULT 'default',
    report_id   TEXT NOT NULL,
    run_id      INTEGER,                      -- runs.id (사용량·도구 호출 기록)
    status      TEXT NOT NULL,                -- briefed(안내) | no_change(새로 알릴 내용 없음) | held(근거 부족 보류) | error
    headline    TEXT,
    relevance   TEXT,                         -- 관심 주제와의 관련성
    body        TEXT,                         -- JSON: changes, evidence, unverified, questions
    reason      TEXT,                         -- 안내하지 않거나 보류한 이유, 오류 내용
    created_at  TEXT NOT NULL,
    read_at     TEXT,
    UNIQUE (user_id, report_id)
);
CREATE INDEX IF NOT EXISTS idx_briefings_created ON briefings(created_at);

-- Agent가 저장한 분석 결과(이후 브리핑에서 '과거 분석'으로 조회)
CREATE TABLE IF NOT EXISTS analysis_notes (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     INTEGER,
    report_id  TEXT,
    topic      TEXT,
    note       TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- Agent 도구 호출 기록
CREATE TABLE IF NOT EXISTS agent_steps (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     INTEGER,
    step       INTEGER,
    tool       TEXT NOT NULL,
    input      TEXT,
    output     TEXT,                          -- 결과 앞부분
    status     TEXT NOT NULL,                 -- ok | error
    seconds    REAL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_steps_run ON agent_steps(run_id);
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def connect(path: Path | None = None):
    path = Path(path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def insert_report(con, **fields) -> None:
    t = now()
    fields = {"registered_at": t, "updated_at": t, **fields}
    cols = ", ".join(fields)
    con.execute(f"INSERT INTO reports ({cols}) VALUES ({', '.join('?' * len(fields))})", tuple(fields.values()))


def get_report(con, report_id: str) -> dict | None:
    row = con.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    return dict(row) if row else None


def list_reports(con, status: str | None = None, sector: str | None = None) -> list[dict]:
    q, args = "SELECT * FROM reports WHERE 1=1", []
    if status:
        q += " AND status = ?"
        args.append(status)
    if sector:
        q += " AND sector = ?"
        args.append(sector)
    q += " ORDER BY report_date DESC, registered_at DESC"
    return [dict(r) for r in con.execute(q, args)]


def update_report(con, report_id: str, **fields) -> None:
    fields["updated_at"] = now()
    sets = ", ".join(f"{k} = ?" for k in fields)
    con.execute(f"UPDATE reports SET {sets} WHERE id = ?", (*fields.values(), report_id))


def log(con, step: str, status: str, message: str = "", report_id: str | None = None,
        seconds: float | None = None) -> None:
    con.execute("INSERT INTO events (report_id, step, status, message, seconds, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (report_id, step, status, message, seconds, now()))


def recent_events(con, limit: int = 50) -> list[dict]:
    return [dict(r) for r in con.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))]


def status_counts(con) -> dict[str, int]:
    return {r["status"]: r["n"] for r in con.execute("SELECT status, COUNT(*) AS n FROM reports GROUP BY status")}


# ── 반복 문장 집계 ─────────────────────────────────────────────────────────────
def add_sentence_keys(con, report_id: str, keys: set[str]) -> None:
    con.executemany("INSERT OR IGNORE INTO sentence_reports (key, report_id) VALUES (?, ?)",
                    [(k, report_id) for k in keys])


def sentence_report_counts(con, keys: set[str]) -> dict[str, int]:
    if not keys:
        return {}
    out: dict[str, int] = {}
    ks = list(keys)
    for s in range(0, len(ks), 500):
        part = ks[s:s + 500]
        q = f"SELECT key, COUNT(*) AS n FROM sentence_reports WHERE key IN ({', '.join('?' * len(part))}) GROUP BY key"
        out.update({r["key"]: r["n"] for r in con.execute(q, part)})
    return out


def remove_sentence_keys(con, report_id: str) -> None:
    con.execute("DELETE FROM sentence_reports WHERE report_id = ?", (report_id,))

"""API 사용량 기록: LLM 호출마다 토큰·비용·시간을, 작업(질문 1건 등)마다 합계를 SQLite에 남긴다.

  with usage.run("qa", question) as r:    # 작업 시작 — 이 안의 LLM 호출은 모두 이 작업에 묶인다
      ...
      r.set(mode="freeform", detail="risk")
  usage.run_summary(r.id)                  # 호출 수·토큰·비용·시간

비용은 아래 가격표(USD / 100만 토큰) 기준 추정치이다. 가격이 바뀌면 PRICES만 고치면 된다.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date

from . import db

# model: (입력, 출력, 캐시 읽기) USD / 1M tokens
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "gpt-4o": (2.50, 10.00, 1.25),
    "gpt-4o-mini": (0.15, 0.60, 0.075),
}
# Haiku 5.5는 입력이 10만 토큰을 넘는 요청에 높은 가격을 적용
LONG_PROMPT = {"claude-haiku-5-5": (100_000, (0.50, 2.50, 0.05))}
CACHE_WRITE_MULT = 1.25


def cost_usd(model: str, input_tokens: int, output_tokens: int,
             cache_read: int = 0, cache_write: int = 0) -> float | None:
    price = PRICES.get(model)
    if price is None:
        return None
    if model in LONG_PROMPT and input_tokens + cache_read + cache_write > LONG_PROMPT[model][0]:
        price = LONG_PROMPT[model][1]
    pin, pout, pcache = price
    return (input_tokens * pin + output_tokens * pout + cache_read * pcache
            + cache_write * pin * CACHE_WRITE_MULT) / 1_000_000


@dataclass
class Run:
    id: int

    def set(self, **fields) -> None:
        with db.connect() as con:
            sets = ", ".join(f"{k} = ?" for k in fields)
            con.execute(f"UPDATE runs SET {sets} WHERE id = ?", (*fields.values(), self.id))


_current: ContextVar[Run | None] = ContextVar("researchmate_run", default=None)


@contextmanager
def run(kind: str, label: str | None = None):
    with db.connect() as con:
        cur = con.execute("INSERT INTO runs (kind, label, created_at) VALUES (?, ?, ?)", (kind, label, db.now()))
        r = Run(cur.lastrowid)
    token = _current.set(r)
    t0 = time.perf_counter()
    try:
        yield r
    except BaseException as e:
        r.set(status="error", error=f"{type(e).__name__}: {e}"[:500], seconds=round(time.perf_counter() - t0, 2))
        raise
    else:
        r.set(status="ok", seconds=round(time.perf_counter() - t0, 2))
    finally:
        _current.reset(token)


def record_call(purpose: str, model: str, input_tokens: int = 0, output_tokens: int = 0,
                cache_read: int = 0, cache_write: int = 0, seconds: float | None = None,
                error: str | None = None) -> None:
    """LLM 호출 1회를 기록한다. 기록 실패가 답변을 막지 않도록 예외는 삼킨다."""
    r = _current.get()
    try:
        with db.connect() as con:
            con.execute(
                "INSERT INTO llm_calls (run_id, purpose, model, input_tokens, output_tokens, cache_read_tokens,"
                " cache_write_tokens, cost_usd, seconds, status, error, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (r.id if r else None, purpose, model, input_tokens, output_tokens, cache_read, cache_write,
                 cost_usd(model, input_tokens, output_tokens, cache_read, cache_write),
                 None if seconds is None else round(seconds, 2), "error" if error else "ok",
                 error[:500] if error else None, db.now()))
    except Exception:   # noqa: BLE001
        pass


_CALL_SUMS = """COUNT(c.id) AS calls,
    COALESCE(SUM(c.input_tokens + c.cache_read_tokens + c.cache_write_tokens), 0) AS input_tokens,
    COALESCE(SUM(c.output_tokens), 0) AS output_tokens,
    COALESCE(SUM(c.cost_usd), 0) AS cost_usd"""


def run_summary(run_id: int) -> dict:
    with db.connect() as con:
        row = con.execute(f"SELECT r.*, {_CALL_SUMS} FROM runs r LEFT JOIN llm_calls c ON c.run_id = r.id "
                          "WHERE r.id = ? GROUP BY r.id", (run_id,)).fetchone()
    return dict(row) if row else {}


def recent_runs(limit: int = 50, kind: str | None = None) -> list[dict]:
    q = f"SELECT r.*, {_CALL_SUMS} FROM runs r LEFT JOIN llm_calls c ON c.run_id = r.id"
    args: list = []
    if kind:
        q += " WHERE r.kind = ?"
        args.append(kind)
    q += " GROUP BY r.id ORDER BY r.id DESC LIMIT ?"
    with db.connect() as con:
        return [dict(x) for x in con.execute(q, (*args, limit))]


def totals(since: str | None = None, kind: str = "qa") -> dict:
    """since(YYYY-MM-DD) 이후 작업 합계: 작업 수, LLM 호출 수, 토큰, 비용, 작업당 평균 시간·비용."""
    where, args = "WHERE r.kind = ?", [kind]
    if since:
        where += " AND r.created_at >= ?"
        args.append(since)
    with db.connect() as con:
        runs_ = con.execute(f"SELECT COUNT(*) AS n, AVG(seconds) AS avg_seconds FROM runs r {where} "
                            "AND r.status != 'running'", args).fetchone()
        calls = con.execute(f"SELECT {_CALL_SUMS} FROM llm_calls c JOIN runs r ON c.run_id = r.id {where}",
                            args).fetchone()
    n = runs_["n"] or 0
    return {"runs": n, "avg_seconds": runs_["avg_seconds"], "calls": calls["calls"],
            "input_tokens": calls["input_tokens"], "output_tokens": calls["output_tokens"],
            "cost_usd": calls["cost_usd"], "avg_cost_usd": calls["cost_usd"] / n if n else None}


def today() -> str:
    return date.today().isoformat()

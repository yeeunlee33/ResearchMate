"""Agent 브리핑: 새 리포트가 사용자 관심 주제와 맞으면 Agent가 과거 자료·다른 증권사 자료와 비교해
의미 있는 변화가 있을 때만 브리핑을 등록한다.

흐름(리포트 1건)
  1. 사전 확인(LLM 호출 없음): 검색 가능 상태, 브리핑 수신 설정, 관심 주제와의 관련성, 이미 처리했는지.
     관련 없으면 Agent를 실행하지 않는다(비용 0).
  2. Agent 실행: 새 리포트 본문과 관심 주제를 주고, Agent가 도구(tools.py)로 과거 브리핑·같은 증권사의
     이전 자료·다른 증권사 자료를 찾아 비교한 뒤 register_briefing으로 결과를 등록한다.
  3. 결과 저장: briefings 테이블에 briefed / no_change / held / error 중 하나. 사용자·리포트당 1건이라
     같은 리포트를 다시 처리해도 브리핑을 반복 생성하지 않는다(error만 다시 시도).

제한: 조회 도구 호출 MAX_LOOKUPS회, 모델 호출 MAX_TURNS회, 실행 시간 TIME_LIMIT초.
한도에 닿으면 지금까지의 근거로 마무리하게 하고, 그래도 등록하지 않으면 보류(held)로 남긴다.
모든 도구 호출은 agent_steps, LLM 호출·비용은 runs/llm_calls(kind='briefing')에 기록된다.

  uv run python -m researchmate.agent.briefing                 # 대상 리포트와 예상 비용만 출력
  uv run python -m researchmate.agent.briefing --yes           # 실행(유료)
  uv run python -m researchmate.agent.briefing --report <id> --yes
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from .. import config, db, interests, usage
from . import tools

MAX_LOOKUPS = 8
MAX_TURNS = 12
TIME_LIMIT = 240            # 초
REPORT_CHARS = 14000        # 프롬프트에 넣는 새 리포트 본문 길이 상한
EFFORT = "medium"
EST_COST_PER_BRIEFING = 0.15  # 사용 기록이 없을 때의 예상 비용(USD)

SYSTEM = """당신은 증권사 산업 리포트를 모니터링하는 리서치 Agent입니다. 사용자의 관심 주제와 관련된 새 리포트가 등록되었습니다.
목표는 사용자가 알아야 할 '의미 있는 변화'가 있을 때만 브리핑하는 것입니다. 새 리포트가 나왔다는 사실만으로는 브리핑하지 않습니다.

의미 있는 변화의 예
- 같은 증권사의 이전 리포트와 비교해 전망·투자의견·핵심 수치·논리가 바뀌었다
- 같은 주제에 대해 다른 증권사와 의견이 뚜렷하게 다르다(또는 의견이 한쪽으로 모인다)
- 관심 주제에 대해 이전 자료에 없던 새 이슈·리스크·근거가 나왔다

진행 방법
1. 새 리포트 본문에서 관심 주제와 관련된 핵심 주장을 정리한다.
2. get_past_briefings로 이미 안내한 내용을 확인한다.
3. search_reports로 같은 증권사의 이전 자료, 필요하면 다른 증권사의 같은 주제 자료를 찾는다. 발췌가 짧으면 get_passages로 원문을 확인한다.
4. 다음 분석에 도움이 될 사실은 save_analysis로 저장한다(선택).
5. register_briefing을 정확히 한 번 호출해 끝낸다.
   - brief: 의미 있는 변화가 있고 근거를 확인했다
   - no_change: 관련은 있지만 이미 안내했거나 기존 자료와 다르지 않다
   - hold: 비교할 자료가 부족하거나 근거를 확인하지 못했다

규칙
- 근거(evidence)에는 이 대화에서 본문이나 도구 결과로 실제 확인한 리포트와 쪽만 넣는다. 추측으로 출처를 만들지 않는다.
- 비교 자료가 없으면 '달라졌다'고 쓰지 않는다. 확인되지 않은 부분은 unverified에 적는다.
- 매수·매도 추천이나 목표 주가 판단을 하지 않는다. 리포트 내용의 요약·비교만 한다.
- 모든 출력은 한국어로, 간결하게 쓴다. 조회 도구는 최대 {max_lookups}회까지 쓸 수 있다."""


# ── 대상 선정 ─────────────────────────────────────────────────────────────────
def precheck(report: dict, it: interests.Interests, user_id: str = "default") -> tuple[bool, list[str] | str]:
    """(실행할지, 관련 이유 목록 또는 실행하지 않는 이유). LLM을 호출하지 않는다."""
    if report.get("status") != "indexed":
        return False, "검색 가능 상태가 아님"
    if not it.briefing:
        return False, "브리핑 수신 꺼짐"
    if it.empty:
        return False, "관심 주제가 없음"
    with db.connect() as con:
        b = con.execute("SELECT status FROM briefings WHERE user_id = ? AND report_id = ?",
                        (user_id, report["id"])).fetchone()
    if b and b["status"] != "error":
        return False, f"이미 처리함({b['status']})"
    reasons = interests.match(report, it, interests.report_text(report["id"]))
    if not reasons:
        return False, "관심 주제와 관련 없음"
    return True, reasons


def pending(user_id: str = "default") -> list[tuple[dict, list[str]]]:
    """브리핑할 리포트(발간일 오래된 순)와 관련 이유."""
    it = interests.get(user_id)
    with db.connect() as con:
        rs = db.list_reports(con, status="indexed")
    out = []
    for r in sorted(rs, key=lambda r: (r["report_date"], r["registered_at"])):
        ok, why = precheck(r, it, user_id)
        if ok:
            out.append((r, why))
    return out


def estimate_cost(n: int) -> tuple[float, str]:
    with db.connect() as con:
        row = con.execute("SELECT COUNT(DISTINCT r.id) AS n, COALESCE(SUM(c.cost_usd), 0) AS cost FROM runs r "
                          "JOIN llm_calls c ON c.run_id = r.id WHERE r.kind = 'briefing' AND r.status = 'ok'").fetchone()
    if row["n"]:
        avg = row["cost"] / row["n"]
        return n * avg, f"지금까지 브리핑 {row['n']}건의 평균 ${avg:.3f} 기준"
    return n * EST_COST_PER_BRIEFING, f"사용 기록이 없어 건당 ${EST_COST_PER_BRIEFING} 가정"


# ── Agent 실행 ────────────────────────────────────────────────────────────────
def _report_prompt(report: dict, it: interests.Interests, reasons: list[str]) -> str:
    from ..ingest import chunk
    parts, n = [], 0
    for c in chunk.load(report["id"]):
        t = f"[p.{c.get('page_start')}] {c.get('text', '')}"
        if n + len(t) > REPORT_CHARS:
            parts.append("(이하 생략 — 필요하면 get_passages로 확인)")
            break
        parts.append(t)
        n += len(t)
    topics = ", ".join(it.keywords) or "(없음)"
    firms = ", ".join(it.firms) or "(없음)"
    secs = ", ".join(it.sectors) or "전체"
    return (f"## 사용자 관심 설정\n관심 주제: {topics}\n관심 증권사: {firms}\n산업 범위: {secs}\n"
            f"이 리포트가 관심 설정과 맞는 이유: {'; '.join(reasons)}\n\n"
            f"## 새 리포트\nreport_id: {report['id']}\n증권사: {report['source_firm']}\n산업: {report['sector']}\n"
            f"발간일: {report['report_date']}\n제목: {report['title']}\n\n" + "\n\n".join(parts))


def _log_step(run_id, step, name, args, output, status, seconds) -> None:
    with db.connect() as con:
        con.execute("INSERT INTO agent_steps (run_id, step, tool, input, output, status, seconds, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (run_id, step, name, json.dumps(args, ensure_ascii=False)[:2000], output[:2000], status,
                     round(seconds, 2), db.now()))


def run_agent(ctx: tools.Context, user_prompt: str, create=None, log=lambda m: None) -> dict:
    """도구 호출 반복. 결과(ctx.result)가 없으면 held로 돌려준다. create: 테스트에서 모델 호출을 바꿔 끼운다."""
    from ..analysis.llm import claude_create
    create = create or claude_create
    messages = [{"role": "user", "content": user_prompt}]
    lookups, step, t0, nudged = 0, 0, time.perf_counter(), False
    for turn in range(MAX_TURNS):
        resp = create("agent", model=config.LLM_STRONG, max_tokens=16000, system=SYSTEM.format(max_lookups=MAX_LOOKUPS),
                      tools=tools.SCHEMAS, messages=messages, output_config={"effort": EFFORT},
                      cache_control={"type": "ephemeral"})
        messages.append({"role": "assistant", "content": resp.content})
        uses = [b for b in resp.content if b.type == "tool_use"]
        over_time = time.perf_counter() - t0 > TIME_LIMIT
        if not uses:
            if ctx.result or nudged or resp.stop_reason == "max_tokens":
                break
            nudged = True
            messages.append({"role": "user", "content": "register_briefing을 호출해 결과를 등록하세요."})
            continue
        results = []
        for u in uses:
            step += 1
            s0 = time.perf_counter()
            limited = u.name in tools.LOOKUP_TOOLS and (lookups >= MAX_LOOKUPS or over_time)
            try:
                if limited:
                    raise tools.ToolError("조회 한도(횟수 또는 시간)에 도달했습니다. 지금까지 확인한 근거로 register_briefing을 호출하세요.")
                if ctx.result and u.name == "register_briefing":
                    raise tools.ToolError("이미 등록했습니다.")
                out = json.dumps(tools.call(ctx, u.name, u.input), ensure_ascii=False)
                status = "ok"
                if u.name in tools.LOOKUP_TOOLS:
                    lookups += 1
            except tools.ToolError as e:
                out, status = str(e), "error"
            _log_step(ctx.run_id, step, u.name, u.input, out, status, time.perf_counter() - s0)
            log(f"  {step}. {u.name} {status}")
            results.append({"type": "tool_result", "tool_use_id": u.id, "content": out,
                            **({"is_error": True} if status == "error" else {})})
        messages.append({"role": "user", "content": results})
        if ctx.result:
            break
    if ctx.result is None:
        return {"status": "held", "headline": "", "relevance": "", "body": {},
                "reason": "Agent가 제한 안에 결과를 등록하지 못함"}
    return ctx.result


def save(user_id: str, report_id: str, run_id: int | None, result: dict) -> None:
    with db.connect() as con:
        con.execute(
            "INSERT INTO briefings (user_id, report_id, run_id, status, headline, relevance, body, reason, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(user_id, report_id) DO UPDATE SET run_id = excluded.run_id, "
            "status = excluded.status, headline = excluded.headline, relevance = excluded.relevance, "
            "body = excluded.body, reason = excluded.reason, created_at = excluded.created_at, read_at = NULL",
            (user_id, report_id, run_id, result["status"], result.get("headline"), result.get("relevance"),
             json.dumps(result.get("body") or {}, ensure_ascii=False), result.get("reason"), db.now()))


def brief_report(report_id: str, retriever=None, user_id: str = "default", create=None,
                 log=lambda m: None) -> dict:
    """리포트 1건 처리. 반환: {"status": ..., "reason"/"headline", "run_id"} (실행하지 않았으면 status='skipped')."""
    with db.connect() as con:
        report = db.get_report(con, report_id)
    if report is None:
        raise KeyError(report_id)
    it = interests.get(user_id)
    ok, why = precheck(report, it, user_id)
    if not ok:
        return {"status": "skipped", "reason": why}
    if retriever is None:
        from ..retrieval.hybrid import HybridRetriever
        retriever = HybridRetriever.load()
    label = f"{report['source_firm']} {report['report_date']} {report['title']}"
    run_id = None
    try:
        with usage.run("briefing", label) as r:
            run_id = r.id
            ctx = tools.Context(report, retriever, user_id, r.id)
            result = run_agent(ctx, _report_prompt(report, it, why), create, log)
            r.set(mode=result["status"])
            save(user_id, report_id, r.id, result)
    except Exception as e:  # noqa: BLE001 — 실패는 error로 남기고 다음에 다시 시도
        result = {"status": "error", "reason": f"{type(e).__name__}: {e}"[:500]}
        save(user_id, report_id, run_id, result)
    return {**result, "run_id": run_id}


# ── 조회(화면용) ──────────────────────────────────────────────────────────────
def list_briefings(user_id: str = "default", statuses=("briefed",), limit: int = 50) -> list[dict]:
    q = ("SELECT b.*, r.source_firm, r.sector, r.report_date, r.title, r.source_url FROM briefings b "
         "JOIN reports r ON r.id = b.report_id WHERE b.user_id = ?")
    args: list = [user_id]
    if statuses:
        q += f" AND b.status IN ({', '.join('?' * len(statuses))})"
        args += list(statuses)
    q += " ORDER BY r.report_date DESC, b.id DESC LIMIT ?"
    with db.connect() as con:
        rows = [dict(x) for x in con.execute(q, (*args, limit))]
    for b in rows:
        b["body"] = json.loads(b["body"] or "{}")
    return rows


def steps(run_id: int) -> list[dict]:
    with db.connect() as con:
        return [dict(x) for x in con.execute("SELECT * FROM agent_steps WHERE run_id = ? ORDER BY step", (run_id,))]


def mark_read(briefing_id: int) -> None:
    with db.connect() as con:
        con.execute("UPDATE briefings SET read_at = ? WHERE id = ? AND read_at IS NULL", (db.now(), briefing_id))


# ── CLI ───────────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Agent 브리핑 생성")
    ap.add_argument("--report", help="이 리포트만 처리")
    ap.add_argument("--yes", action="store_true", help="비용 확인 없이 실행")
    a = ap.parse_args(argv)

    if a.report:
        with db.connect() as con:
            r = db.get_report(con, a.report)
        if r is None:
            print(f"없는 리포트입니다: {a.report}", file=sys.stderr)
            return 2
        ok, why = precheck(r, interests.get())
        targets = [(r, why)] if ok else []
        if not ok:
            print(f"{a.report}: 실행하지 않음 — {why}")
    else:
        targets = pending()
    if not targets:
        print("브리핑할 리포트가 없습니다.")
        return 0
    cost, basis = estimate_cost(len(targets))
    print(f"브리핑 대상 {len(targets)}건, 예상 비용 약 ${cost:.2f} ({basis}), 모델 {config.LLM_STRONG}")
    for r, why in targets:
        print(f"  - {r['source_firm']} {r['report_date']} {r['title']}  ← {'; '.join(why)}")
    if not a.yes:
        print("실행하려면 --yes를 붙여 다시 실행하세요.")
        return 0
    from ..retrieval.hybrid import HybridRetriever
    retriever = HybridRetriever.load()
    for r, _ in targets:
        print(f"\n{r['source_firm']} {r['report_date']} {r['title']}")
        res = brief_report(r["id"], retriever, log=print)
        print(f"  → {res['status']}: {res.get('headline') or res.get('reason') or ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

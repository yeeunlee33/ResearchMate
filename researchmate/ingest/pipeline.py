"""자동 처리 파이프라인: 등록된 리포트를 파싱 → 정제 → 청킹 → 색인까지 처리하고 상태를 기록한다.

작업 큐는 SQLite의 status다. 등록되면 registered, 단계마다 parsed → cleaned → chunked → indexed.
실패하면 failed + 실패 단계(step)와 원인(error)을 남기고, 다시 실행하면 실패한 단계부터 이어서 한다.
중복 리포트(같은 본문)는 정제 단계에서 duplicate로 표시하고 색인하지 않는다.

사용
  uv run python -m researchmate.ingest.pipeline              # 처리 대기·실패 리포트 처리
  uv run python -m researchmate.ingest.pipeline --watch      # 받은 편지함 등록 + 처리를 주기적으로 반복
  uv run python -m researchmate.ingest.pipeline --reclean    # 모든 리포트를 정제부터 다시(법적 고지 판정 갱신)
  uv run python -m researchmate.ingest.pipeline --report <id>

.env에 RM_AUTO_BRIEFING=1이면 색인된 리포트마다 Agent 브리핑도 만든다(researchmate/agent/briefing.py).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
import traceback

from .. import db
from . import chunk as chunk_step
from . import clean as clean_step
from . import index as index_step
from . import parse as parse_step

ORDER = ["registered", "parsed", "cleaned", "chunked", "indexed"]
STEP_FROM_STATUS = {"registered": "parse", "parsed": "clean", "cleaned": "chunk", "chunked": "index"}


def _content_hash(doc: dict) -> str:
    return hashlib.sha1("".join(t.get("text", "") for t in doc.get("texts", [])).encode("utf-8")).hexdigest()


def _find_same_content(con, report_id: str, h: str) -> str | None:
    for r in db.list_reports(con):
        if r["id"] != report_id and r["status"] in ("cleaned", "chunked", "indexed") and r.get("content_hash") == h:
            return r["id"]
    return None


def process(report_id: str, start: str | None = None) -> str:
    """리포트 1건 처리. 반환: 최종 상태"""
    with db.connect() as con:
        r = db.get_report(con, report_id)
    if r is None:
        raise KeyError(report_id)
    if r["status"] == "duplicate":
        return "duplicate"
    if start is None:
        start = STEP_FROM_STATUS.get(r["status"]) if r["status"] != "failed" else (r.get("step") or "parse")
    if start is None:
        return r["status"]
    steps = ["parse", "clean", "chunk", "index"]
    for step in steps[steps.index(start):]:
        t0 = time.perf_counter()
        try:
            with db.connect() as con:
                r = db.get_report(con, report_id)
                if step == "parse":
                    info = parse_step.parse(r)
                    db.update_report(con, report_id, status="parsed", step=None, error=None, pages=info.get("pages"))
                    msg = f"{info.get('pages')}쪽"
                elif step == "clean":
                    doc = parse_step.load(report_id)
                    h = _content_hash(doc)
                    dup = _find_same_content(con, report_id, h)
                    if dup:
                        db.update_report(con, report_id, status="duplicate", duplicate_of=dup, error=None)
                        db.log(con, step, "info", f"본문이 같은 리포트가 있음: {dup}", report_id)
                        return "duplicate"
                    info = clean_step.clean(con, r, doc)
                    db.update_report(con, report_id, status="cleaned", content_hash=h, error=None)
                    msg = f"블록 {info['blocks']}, 제거 {info['removed']}"
                elif step == "chunk":
                    n = chunk_step.chunk(report_id, clean_step.load(report_id))
                    db.update_report(con, report_id, status="chunked", n_chunks=n, error=None)
                    msg = f"청크 {n}개"
                else:
                    n = index_step.index(report_id, chunk_step.load(report_id))
                    db.update_report(con, report_id, status="indexed", n_chunks=n, error=None)
                    msg = f"색인 {n}개"
                db.log(con, step, "ok", msg, report_id, round(time.perf_counter() - t0, 1))
        except Exception as e:  # 실패 원인을 남기고 다음 리포트로 넘어간다
            with db.connect() as con:
                db.update_report(con, report_id, status="failed", step=step, error=f"{type(e).__name__}: {e}"[:500])
                db.log(con, step, "error", traceback.format_exc()[-800:], report_id, round(time.perf_counter() - t0, 1))
            return "failed"
    return "indexed"


def pending_ids() -> list[str]:
    with db.connect() as con:
        return [r["id"] for r in db.list_reports(con)
                if r["status"] in ("registered", "parsed", "cleaned", "chunked", "failed")]


def process_pending(log=print) -> dict[str, int]:
    """대기·실패 리포트를 처리한다. 처리 중에 새로 등록된 리포트도 이어서 처리한다(이번 실행에서 각 1회)."""
    done: dict[str, int] = {}
    tried: set[str] = set()
    while ids := [i for i in pending_ids() if i not in tried]:
        for rid in ids:
            tried.add(rid)
            st = process(rid)
            done[st] = done.get(st, 0) + 1
            log(f"[{len(tried)}] {rid} → {st}")
            if st == "indexed":
                _auto_briefing(rid, log)
    return done


def _auto_briefing(report_id: str, log=print) -> None:
    """RM_AUTO_BRIEFING=1이면 색인 직후 Agent 브리핑(관심 주제와 맞는 리포트만, 실패해도 처리는 계속)."""
    from .. import config
    if not config.AUTO_BRIEFING:
        return
    from ..agent.briefing import brief_report
    try:
        res = brief_report(report_id)
        log(f"    브리핑: {res['status']} {res.get('headline') or res.get('reason') or ''}")
    except Exception as e:  # noqa: BLE001
        log(f"    브리핑 실패: {type(e).__name__}: {e}")


def reclean_all(log=print) -> None:
    """반복 문장 집계가 쌓인 뒤 모든 리포트를 정제부터 다시 처리한다(파싱은 다시 하지 않음)."""
    with db.connect() as con:
        ids = [r["id"] for r in db.list_reports(con) if r["status"] in ("cleaned", "chunked", "indexed")]
    for rid in ids:
        log(f"{rid} → {process(rid, start='clean')}")


class AlreadyRunning(RuntimeError):
    pass


class single_instance:
    """처리 프로세스가 동시에 둘 돌지 않게 하는 파일 잠금(프로세스가 끝나면 OS가 풀어 준다)."""

    def __enter__(self):
        from .. import config
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.f = open(config.DATA_DIR / "pipeline.lock", "a+")
        try:
            if sys.platform == "win32":
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            self.f.close()
            raise AlreadyRunning("다른 처리 프로세스가 실행 중입니다") from e
        return self

    def __exit__(self, *exc):
        self.f.close()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        with single_instance():
            _main()
    except AlreadyRunning as e:
        print(e)


def _main():
    ap = argparse.ArgumentParser(description="등록된 리포트 자동 처리")
    ap.add_argument("--report")
    ap.add_argument("--reclean", action="store_true")
    ap.add_argument("--watch", action="store_true", help="받은 편지함 등록 + 처리를 반복")
    ap.add_argument("--interval", type=int, default=60)
    a = ap.parse_args()
    if a.report:
        print(process(a.report))
    elif a.reclean:
        reclean_all()
    elif a.watch:
        from .register import register_inbox
        print(f"감시 시작: {a.interval}초마다 받은 편지함 확인 (Ctrl+C로 종료)")
        while True:
            for name, msg in register_inbox():
                print(f"{name}: {msg}")
            if pending_ids():
                print(process_pending())
            time.sleep(a.interval)
    else:
        print(process_pending())


if __name__ == "__main__":
    main()

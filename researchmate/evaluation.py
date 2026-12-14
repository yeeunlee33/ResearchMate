"""평가: 평가 질문 파일로 검색 정확도(무료)와 답변 품질·비용(유료)을 잰다.

  uv run python -m researchmate.evaluation eval/questions.jsonl              # 검색 평가 (LLM 호출 없음)
  uv run python -m researchmate.evaluation eval/questions.jsonl --answer     # + 답변 평가 (예상 비용만 출력)
  uv run python -m researchmate.evaluation eval/questions.jsonl --answer --yes   # 실제 실행 (유료)

질문 파일 (JSONL, 한 줄에 질문 하나)
  {"id": "q001", "question": "...", "sector": "반도체", "type": "fact_lookup",
   "gold": [{"firm": "하나증권", "date": "2026-11-20", "pages": [2]}]}
  {"id": "q040", "question": "...", "answerable": false, "note": "범위 밖 산업"}
  - gold: 정답 근거 리포트. report_id 또는 firm+date(같은 날 여러 건이면 title 일부도)로 지정
  - pages: 정답 근거가 있는 쪽(선택). 있으면 쪽 단위 적중도 잰다
  - answerable=false: 자료로 답할 수 없는 질문. 답변 평가에서 판단을 보류했는지 본다
  - sector / period(YYYY-MM): 검색 평가에서 쓸 조건(선택). 실제 서비스에서는 질문 분석이 정한다
  - type: 기대하는 질문 유형(선택). 답변 평가에서 질문 분석이 맞혔는지 본다

결과: data/eval/<시각>/ 에 retrieval.csv, answer.csv, summary.json
  검색: hit@1·3·5(정답 리포트가 상위 k개 리포트 안에), MRR, 쪽 적중@5
  답변: 출처 포함률(정답 리포트가 출처에 있는지), 판단 보류 정확도, 유형 정확도, 질문당 비용·시간
  근거 일치성(주장이 원문과 맞는지)은 answer.csv의 답변·출처를 보고 사람이 확인한다.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import config, db, usage

ABSTAIN_MODES = {"not_found", "out_of_scope", "blocked"}
ABSTAIN_PHRASES = ("확인할 수 없", "찾을 수 없", "답변을 보류", "판단을 보류", "자료가 없")
DEFAULT_COST_PER_QUESTION = 0.05      # 사용량 기록이 없을 때 쓰는 질문당 예상 비용(USD)
KS = (1, 3, 5)


class QuestionFileError(ValueError):
    pass


@dataclass
class Gold:
    report_id: str | None = None
    firm: str | None = None
    date: str | None = None
    title: str | None = None
    pages: list[int] = field(default_factory=list)


@dataclass
class Question:
    id: str
    question: str
    answerable: bool = True
    gold: list[Gold] = field(default_factory=list)
    sector: str | None = None
    period: str | None = None
    type: str | None = None
    note: str = ""


# ── 질문 파일 ─────────────────────────────────────────────────────────────────
def load_questions(path: Path) -> list[Question]:
    out, seen = [], set()
    with open(path, encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if not line.strip() or line.lstrip().startswith("//"):
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError as e:
                raise QuestionFileError(f"{path}:{n}: JSON 형식 오류 ({e.msg})") from None
            qid, text = str(d.get("id") or "").strip(), str(d.get("question") or "").strip()
            if not qid or not text:
                raise QuestionFileError(f"{path}:{n}: id와 question은 필수입니다")
            if qid in seen:
                raise QuestionFileError(f"{path}:{n}: id가 중복됩니다: {qid}")
            seen.add(qid)
            golds = [Gold(report_id=g.get("report_id"), firm=g.get("firm"), date=g.get("date"), title=g.get("title"),
                          pages=[int(p) for p in g.get("pages") or []]) for g in d.get("gold") or []]
            answerable = bool(d.get("answerable", True))
            if answerable and not golds:
                raise QuestionFileError(f"{path}:{n}: 답할 수 있는 질문({qid})에는 gold가 필요합니다")
            out.append(Question(qid, text, answerable, golds, d.get("sector"), d.get("period"), d.get("type"),
                                d.get("note") or ""))
    return out


def resolve_gold(questions: list[Question], reports: list[dict] | None = None) -> list[str]:
    """firm+date(+title)로 적은 정답 리포트를 report_id로 바꾼다. 찾지 못한 항목의 설명 목록을 돌려준다."""
    if reports is None:
        with db.connect() as con:
            reports = db.list_reports(con)
    from .firms import canonical
    ids = {r["id"] for r in reports}
    problems = []
    for q in questions:
        for g in q.gold:
            if g.report_id:
                if g.report_id not in ids:
                    problems.append(f"{q.id}: 등록되지 않은 report_id {g.report_id}")
                continue
            cand = [r for r in reports if r["source_firm"] == canonical(g.firm or "") and r["report_date"] == g.date
                    and (not g.title or g.title in r["title"])]
            if len(cand) == 1:
                g.report_id = cand[0]["id"]
            else:
                what = f"{g.firm} {g.date}" + (f" '{g.title}'" if g.title else "")
                problems.append(f"{q.id}: {what} → " + ("해당 리포트 없음" if not cand else
                                                         f"{len(cand)}건이 맞음(title로 구분 필요)"))
    return problems


# ── 검색 평가 (무료) ──────────────────────────────────────────────────────────
def _report_ranking(docs) -> tuple[list[str], dict[str, set[int]]]:
    """청크 순위 → 리포트 순위(처음 나온 순서)와 리포트별로 검색된 쪽."""
    order, pages = [], {}
    for d in docs:
        m = d.metadata
        rid = m.get("report_id")
        if rid not in pages:
            order.append(rid)
            pages[rid] = set()
        if m.get("page_start"):
            pages[rid].update(range(int(m["page_start"]), int(m.get("page_end") or m["page_start"]) + 1))
    return order, pages


def eval_retrieval(retriever, questions: list[Question], k_chunks: int = 40, top_reports: int = 5) -> list[dict]:
    rows = []
    for q in questions:
        if not q.answerable:
            continue
        gold = {g.report_id for g in q.gold if g.report_id}
        docs = retriever.search(q.question, k=k_chunks, sectors=[q.sector] if q.sector else None, period=q.period)
        order, _ = _report_ranking(docs)
        rank = next((i + 1 for i, rid in enumerate(order) if rid in gold), None)
        _, top_pages = _report_ranking(docs[:_chunks_covering(docs, top_reports)])
        gold_pages = [(g.report_id, set(g.pages)) for g in q.gold if g.report_id and g.pages]
        page_hit = (any(top_pages.get(rid, set()) & ps for rid, ps in gold_pages) if gold_pages else None)
        row = {"id": q.id, "question": q.question, "gold_reports": len(gold), "rank": rank,
               "rr": round(1 / rank, 4) if rank else 0.0, "page_hit@5": page_hit,
               "top_reports": " | ".join(_label(retriever, rid) for rid in order[:top_reports])}
        row.update({f"hit@{k}": bool(rank and rank <= k) for k in KS})
        rows.append(row)
    return rows


def _chunks_covering(docs, n_reports: int) -> int:
    """상위 n개 리포트에 속하는 청크까지의 개수."""
    seen = set()
    for i, d in enumerate(docs):
        seen.add(d.metadata.get("report_id"))
        if len(seen) > n_reports:
            return i
    return len(docs)


def _label(retriever, rid: str) -> str:
    for m in getattr(retriever, "metas", []):
        if m.get("report_id") == rid:
            return f"{m.get('source_firm')} {m.get('report_date')}"
    return str(rid)


def summarize_retrieval(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"questions": 0}
    s = {"questions": n, **{f"hit@{k}": round(sum(r[f"hit@{k}"] for r in rows) / n, 3) for k in KS},
         "mrr": round(sum(r["rr"] for r in rows) / n, 3)}
    ph = [r["page_hit@5"] for r in rows if r["page_hit@5"] is not None]
    s["page_hit@5"] = round(sum(ph) / len(ph), 3) if ph else None
    s["page_questions"] = len(ph)
    return s


# ── 답변 평가 (유료) ──────────────────────────────────────────────────────────
def abstained(res: dict) -> bool:
    if res["mode"] in ABSTAIN_MODES:
        return True
    head = (res.get("answer") or "")[:400]
    return any(p in head for p in ABSTAIN_PHRASES)


def eval_answers(retriever, questions: list[Question], reranker=None, progress=print) -> list[dict]:
    from .analysis.qa import answer_question
    rows = []
    for i, q in enumerate(questions, 1):
        progress(f"[{i}/{len(questions)}] {q.id} {q.question}")
        try:
            res = answer_question(retriever, q.question, reranker=reranker)
        except Exception as e:  # noqa: BLE001 — 한 질문의 실패가 평가 전체를 멈추지 않게
            rows.append({"id": q.id, "question": q.question, "answerable": q.answerable, "mode": "error",
                         "error": f"{type(e).__name__}: {e}"})
            continue
        cited = {s["report_id"] for s in res["sources"]}
        gold = {g.report_id for g in q.gold if g.report_id}
        u = res.get("usage") or {}
        rows.append({
            "id": q.id, "question": q.question, "answerable": q.answerable, "mode": res["mode"],
            "type": res["question_type"], "expected_type": q.type,
            "type_ok": (res["question_type"] == q.type) if q.type else None,
            "gold_cited": (bool(gold & cited) if gold else None) if q.answerable else None,
            "abstained": abstained(res),
            "abstain_ok": abstained(res) if not q.answerable else None,
            "sources": " | ".join(f"{s['source_firm']} {s['report_date']} p.{','.join(map(str, s['pages'][:6]))}"
                                  for s in res["sources"]),
            "calls": u.get("calls"), "cost_usd": round(u.get("cost_usd") or 0, 4), "seconds": u.get("seconds"),
            "answer": res["answer"], "error": "",
        })
    return rows


def _rate(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return (round(sum(vals) / len(vals), 3) if vals else None), len(vals)


def summarize_answers(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["mode"] != "error"]
    s = {"questions": len(rows), "errors": len(rows) - len(ok)}
    for key, name in [("gold_cited", "gold_cited_rate"), ("abstain_ok", "abstain_accuracy"), ("type_ok", "type_accuracy")]:
        s[name], s[name.replace("_rate", "").replace("_accuracy", "") + "_n"] = _rate(ok, key)
    # 답할 수 있는 질문에서 판단을 보류한 비율(낮을수록 좋음)
    s["false_abstain_rate"], _ = _rate([{"x": r["abstained"]} for r in ok if r["answerable"]], "x")
    if ok:
        s["total_cost_usd"] = round(sum(r["cost_usd"] for r in ok), 4)
        s["avg_cost_usd"] = round(s["total_cost_usd"] / len(ok), 4)
        secs = [r["seconds"] for r in ok if r["seconds"] is not None]
        s["avg_seconds"] = round(sum(secs) / len(secs), 1) if secs else None
    return s


def estimate_cost(n_questions: int) -> tuple[float, str]:
    t = usage.totals()
    if t["avg_cost_usd"]:
        return n_questions * t["avg_cost_usd"], f"지금까지 질문 {t['runs']}건의 평균 ${t['avg_cost_usd']:.3f} 기준"
    return n_questions * DEFAULT_COST_PER_QUESTION, f"사용 기록이 없어 질문당 ${DEFAULT_COST_PER_QUESTION} 가정"


# ── 저장 ──────────────────────────────────────────────────────────────────────
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ResearchMate 평가")
    ap.add_argument("questions", type=Path)
    ap.add_argument("--answer", action="store_true", help="답변 평가도 실행(LLM 호출, 유료)")
    ap.add_argument("--yes", action="store_true", help="답변 평가 비용 확인 없이 실행")
    ap.add_argument("--rerank", action="store_true", help="답변 평가에서 재정렬 모델 사용")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    try:
        questions = load_questions(a.questions)
    except (OSError, QuestionFileError) as e:
        print(f"질문 파일 오류: {e}", file=sys.stderr)
        return 2
    problems = resolve_gold(questions)
    if problems:
        print("정답 리포트를 찾지 못한 항목이 있습니다(검색 평가에서 오답으로 계산됨):")
        for p in problems:
            print("  -", p)

    from .retrieval.hybrid import HybridRetriever
    retriever = HybridRetriever.load()
    if len(retriever) == 0:
        print("검색 가능한 리포트가 없습니다.", file=sys.stderr)
        return 2
    out = a.out or config.DATA_DIR / "eval" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    rrows = eval_retrieval(retriever, questions)
    summary = {"questions_file": str(a.questions), "n_questions": len(questions),
               "n_reports_indexed": len({m.get("report_id") for m in retriever.metas}),
               "unresolved_gold": problems, "retrieval": summarize_retrieval(rrows)}
    write_csv(out / "retrieval.csv", rrows)
    print("\n[검색] " + json.dumps(summary["retrieval"], ensure_ascii=False))

    if a.answer:
        cost, basis = estimate_cost(len(questions))
        print(f"\n답변 평가: 질문 {len(questions)}개, 예상 비용 약 ${cost:.2f} ({basis}), 모델 {config.LLM_FAST} / {config.LLM_STRONG}")
        if not a.yes:
            print("실행하려면 --yes를 붙여 다시 실행하세요.")
        else:
            reranker = None
            if a.rerank:
                from .retrieval.models import get_reranker
                reranker = get_reranker()
            arows = eval_answers(retriever, questions, reranker)
            summary["answer"] = summarize_answers(arows)
            write_csv(out / "answer.csv", arows)
            print("\n[답변] " + json.dumps(summary["answer"], ensure_ascii=False))

    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n결과: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

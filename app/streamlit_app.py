"""ResearchMate 웹 화면.

  uv run streamlit run app/streamlit_app.py

화면: 대시보드 / 질문·분석 / Agent 브리핑 / 리포트 목록·등록 / 관심 주제 설정
리포트를 등록하면 처리 파이프라인을 별도 프로세스로 띄워 백그라운드에서 처리한다(파싱에 수 분).
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from researchmate import config, db, demo, interests, usage  # noqa: E402
from researchmate.firms import FIRM_NAMES  # noqa: E402
from researchmate.render import bold_html  # noqa: E402
from researchmate.ingest.register import RegistrationError, find_existing, register_pdf  # noqa: E402
from researchmate.retrieval import store  # noqa: E402

st.set_page_config(page_title="ResearchMate", page_icon="📊", layout="wide")


# ── 데모 모드: 접속 코드 · 데이터 준비 ─────────────────────────────────────────
@st.cache_resource(show_spinner="리포트 색인과 검색 모델을 준비하는 중입니다(처음 한 번, 2~3분)...")
def prepare_demo_data():
    demo.fetch_data()
    return True


if demo.ENABLED:
    if not st.session_state.get("demo_ok"):
        st.title("📊 ResearchMate")
        st.caption("증권사 리포트 기반 AI 리서치 · 평가용 데모")
        with st.form("access"):
            code = st.text_input("접속 코드", type="password")
            if st.form_submit_button("입장", type="primary"):
                if demo.check_code(code):
                    st.session_state["demo_ok"] = True
                    st.rerun()
                st.error("접속 코드가 맞지 않습니다.")
        st.stop()
    prepare_demo_data()

STATUS_LABEL = {"registered": "대기", "parsed": "처리 중", "cleaned": "처리 중", "chunked": "처리 중",
                "indexed": "완료", "failed": "실패", "duplicate": "중복"}
EXAMPLES = [
    "최근 반도체 업종에 대한 증권사별 의견 차이를 비교해줘",
    "자동차 업종에서 언급된 리스크 요인을 정리해줘",
    "HBM 수요 전망에 대해 증권사들이 공통으로 강조하는 점은?",
    "현대차 실적 추정치는 어떤 가정에서 나왔어?",
]


# ── 자원 ──────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="검색기를 불러오는 중...")
def load_retriever(version: str):
    from researchmate.retrieval.hybrid import HybridRetriever
    return HybridRetriever.load()


@st.cache_resource(show_spinner="재정렬 모델을 불러오는 중...")
def load_reranker():
    from researchmate.retrieval.models import get_reranker
    return get_reranker()


def reports(status=None, sector=None):
    with db.connect() as con:
        return db.list_reports(con, status=status, sector=sector)


def fmt_usage(u: dict) -> str:
    """작업 1건의 사용량을 한 줄로."""
    if u.get("calls"):
        parts = [f"LLM 호출 {u['calls']}회", f"토큰 입력 {u['input_tokens']:,} / 출력 {u['output_tokens']:,}",
                 f"약 ${u['cost_usd']:.3f}"]
    else:
        parts = ["LLM 호출 없음"]
    return " · ".join(parts + [f"{u.get('seconds') or 0:.1f}초"])


def section_usage():
    st.subheader("API 사용량")
    t_all, t_today = usage.totals(), usage.totals(since=usage.today())
    c = st.columns(4)
    c[0].metric(f"오늘 비용 (질문 {t_today['runs']}건)", f"${t_today['cost_usd']:.3f}")
    c[1].metric(f"누적 비용 (질문 {t_all['runs']}건)", f"${t_all['cost_usd']:.3f}")
    c[2].metric("질문당 평균 비용", "-" if t_all["avg_cost_usd"] is None else f"${t_all['avg_cost_usd']:.3f}")
    c[3].metric("질문당 평균 시간", "-" if t_all["avg_seconds"] is None else f"{t_all['avg_seconds']:.1f}초")
    st.caption(f"누적 LLM 호출 {t_all['calls']}회 · 입력 {t_all['input_tokens']:,} / 출력 {t_all['output_tokens']:,} 토큰. "
               "비용은 모델 가격표 기준 추정치입니다.")
    runs = usage.recent_runs(30)
    if runs:
        with st.expander("최근 질문별 사용량"):
            st.dataframe([{"시각": r["created_at"], "질문": r["label"], "유형": r["detail"], "처리": r["mode"],
                           "호출": r["calls"], "입력 토큰": r["input_tokens"], "출력 토큰": r["output_tokens"],
                           "비용($)": round(r["cost_usd"], 4), "시간(초)": r["seconds"], "상태": r["status"]}
                          for r in runs], use_container_width=True, hide_index=True)


def report_line(r: dict) -> str:
    link = f" [원문]({r['source_url']})" if r.get("source_url") else ""
    return f"**{r['title']}** · {r['source_firm']} · {r['report_date']}{link}"


def section_interests():
    st.subheader("관심 주제 리포트")
    it = interests.get()
    if it.empty:
        st.info("HBM, 관세처럼 관심 주제를 등록하면 관련 리포트를 여기에 모아 보여줍니다. ('관심 주제 설정' 화면)")
        return
    ms = interests.matching_reports(it)
    new = sum(r["new"] for r in ms)
    st.caption(f"관심 주제: {', '.join(it.keywords) or '-'} · 맞는 리포트 {len(ms)}건" + (f" · 최근 {interests.NEW_DAYS}일 내 새 리포트 {new}건" if new else ""))
    if not ms:
        st.caption("아직 관심 주제와 맞는 리포트가 없습니다.")
    for r in ms[:10]:
        badge = "🆕 " if r["new"] else ""
        st.markdown(f"- {badge}{report_line(r)}  \n  <small>{' · '.join(r['reasons'])}</small>",
                    unsafe_allow_html=True)


def start_processing():
    """처리 파이프라인을 백그라운드 프로세스로 실행한다(이미 돌고 있으면 대기 중인 리포트만 이어서 처리)."""
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    subprocess.Popen([sys.executable, "-m", "researchmate.ingest.pipeline"], cwd=ROOT, creationflags=flags,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


PAGES = ["대시보드", "질문 · 분석", "Agent 브리핑", "리포트 목록 · 등록", "관심 주제 설정"]


def unread_briefings() -> int:
    with db.connect() as con:
        return con.execute("SELECT COUNT(*) FROM briefings WHERE user_id = 'default' AND status = 'briefed' "
                           "AND read_at IS NULL").fetchone()[0]


def ask(question: str):
    """후속 질문 버튼: 질문 화면으로 옮겨 질문 칸을 채운다(위젯 콜백에서 호출)."""
    st.session_state["page"] = "질문 · 분석"
    st.session_state["question"] = question


# ── 사이드바 ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 ResearchMate")
    n_unread = unread_briefings()
    page = st.radio("화면", PAGES, key="page", label_visibility="collapsed",
                    format_func=lambda p: f"{p} 🔔{n_unread}" if p == "Agent 브리핑" and n_unread else p)
    st.divider()
    if demo.ENABLED:
        _s = demo.load()
        st.caption(f"평가용 데모 · 남은 질문 {demo.remaining('question', _s)}회 · "
                   f"남은 Agent 실행 {demo.remaining('briefing', _s)}회")
    st.caption(f"분석 범위: {' · '.join(config.SECTORS)} 산업 리포트")
    st.caption("원문 PDF는 재배포하지 않고 원문 링크로 안내합니다. 투자 권유가 아닌 자료 기반 정보 제공 서비스입니다.")


# ── 대시보드 ──────────────────────────────────────────────────────────────────
def page_dashboard():
    st.title("리서치 대시보드")
    rs = reports()
    done = [r for r in rs if r["status"] == "indexed"]
    c = st.columns(4)
    c[0].metric("등록 리포트", len(rs))
    c[1].metric("검색 가능", len(done))
    c[2].metric("처리 대기·진행", sum(r["status"] in ("registered", "parsed", "cleaned", "chunked") for r in rs))
    c[3].metric("실패", sum(r["status"] == "failed" for r in rs))
    if not rs:
        st.info("아직 등록된 리포트가 없습니다. '리포트 목록 · 등록'에서 PDF를 등록하세요.")
        section_usage()
        return
    n = unread_briefings()
    if n:
        st.info(f"🔔 읽지 않은 Agent 브리핑이 {n}건 있습니다. 왼쪽 'Agent 브리핑' 화면에서 확인하세요.")
    section_interests()
    cols = st.columns(len(config.SECTORS))
    for col, sec in zip(cols, config.SECTORS):
        sr = [r for r in done if r["sector"] == sec]
        with col:
            st.subheader(sec)
            st.caption(f"검색 가능 {len(sr)}건 · 증권사 {len({r['source_firm'] for r in sr})}곳"
                       + (f" · 최근 발간 {sr[0]['report_date']}" if sr else ""))
            for r in sr[:5]:
                link = f"[원문]({r['source_url']})" if r.get("source_url") else ""
                st.markdown(f"- **{r['title']}** · {r['source_firm']} · {r['report_date']} {link}")
    section_usage()
    with st.expander("최근 처리 기록"):
        with db.connect() as con:
            ev = db.recent_events(con, 30)
        st.dataframe([{k: e[k] for k in ("created_at", "report_id", "step", "status", "message", "seconds")} for e in ev],
                     use_container_width=True, hide_index=True)


# ── 질문 · 분석 ───────────────────────────────────────────────────────────────
def page_qa():
    st.title("질문 · 분석")
    st.caption("등록된 증권사 리포트에 근거해 답하고, 참고 리포트와 발간일을 함께 보여줍니다.")
    retriever = load_retriever(store.version())
    if len(retriever) == 0:
        st.warning("검색 가능한 리포트가 없습니다. 리포트를 등록하고 처리가 끝난 뒤 다시 시도하세요.")
        return
    use_rerank = False if demo.ENABLED else st.toggle("재정렬 모델 사용 (더 정확, 답변이 10초 정도 느려짐)", value=False)
    if demo.ENABLED:
        left_q = demo.remaining("question")
        st.info(f"평가용 데모입니다. 질문은 **{left_q}회** 더 할 수 있습니다(질문 1회 약 15~40초). "
                "횟수를 다 써도 Agent 브리핑과 리포트 목록은 계속 볼 수 있습니다.")
    st.markdown("**예시 질문**")
    ex_cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if ex_cols[i % 2].button(ex, key=f"ex{i}", use_container_width=True):
            st.session_state["question"] = ex
    q = st.text_area("질문", key="question", height=80, placeholder="예: 최근 반도체 업종 전망에서 달라진 점은?")
    if not st.button("분석 보고서 생성", type="primary",
                     disabled=not q.strip() or (demo.ENABLED and demo.remaining("question") <= 0)):
        return
    started = None
    if demo.ENABLED:
        ok, started = demo.try_start("question")
        if not ok:
            st.warning("데모 질문 횟수를 모두 사용했습니다.")
            return

    from researchmate.analysis.qa import answer_question
    reranker = None
    if use_rerank:
        try:
            reranker = load_reranker()
        except FileNotFoundError as e:
            st.warning(f"재정렬 모델이 없어 끄고 진행합니다: {e}")
    with st.status("분석 중...", expanded=False) as s:
        try:
            res = answer_question(retriever, q.strip(), reranker=reranker, progress=lambda m: s.update(label=m))
        except Exception as e:  # noqa: BLE001
            s.update(label="실패", state="error")
            st.error(f"분석 중 오류가 발생했습니다: {type(e).__name__}: {e}")
            return
        finally:
            if started:
                demo.finish(started)
        s.update(label="완료", state="complete")

    left, right = st.columns([2, 1])
    with left:
        if res["type_label"]:
            st.caption(f"질문 유형: {res['type_label']}")
        st.markdown(bold_html(res["answer"]), unsafe_allow_html=True)
        st.caption(fmt_usage(res["usage"]))
    with right:
        st.subheader("참고 리포트")
        if not res["sources"]:
            st.caption("참고한 리포트가 없습니다.")
        for i, s in enumerate(res["sources"], 1):
            pages = f" · {', '.join(map(str, s['pages'][:6]))}쪽" if s["pages"] else ""
            st.markdown(f"**[{i}] {s['title']}**  \n{s['source_firm']} · {s['report_date']}{pages}")
            if s.get("source_url"):
                st.markdown(f"[원문 보기 →]({s['source_url']})")
        if res["docs"]:
            with st.expander(f"근거 구간 {len(res['docs'])}개"):
                for d in res["docs"]:
                    m = d.metadata
                    st.caption(f"{m.get('source_firm')} · {m.get('report_date')} · p.{m.get('page_start')}")
                    st.text(d.page_content[:500])



# ── Agent 브리핑 ──────────────────────────────────────────────────────────────
STATUS_TEXT = {"briefed": "브리핑", "no_change": "새 내용 없음", "held": "보류", "error": "오류"}
TOOL_TEXT = {"list_new_reports": "새 리포트 목록", "search_reports": "리포트 검색", "get_passages": "본문 확인",
             "get_past_briefings": "과거 브리핑 조회", "save_analysis": "분석 메모 저장",
             "register_briefing": "브리핑 등록"}


def section_run_briefings():
    from researchmate.agent import briefing
    it = interests.get()
    if it.empty:
        st.info("관심 주제(예: HBM, 관세)나 관심 증권사를 먼저 등록하세요. ('관심 주제 설정' 화면)")
        return
    if not it.briefing:
        st.info("브리핑 받기가 꺼져 있습니다. '관심 주제 설정'에서 켤 수 있습니다.")
        return
    todo = briefing.pending()
    if not todo:
        st.caption("관심 설정과 맞는 새 리포트는 모두 확인했습니다.")
        return
    st.markdown(f"관심 설정과 맞지만 아직 확인하지 않은 리포트가 **{len(todo)}건** 있습니다(발간일 순).")
    if demo.ENABLED:
        left_b = demo.remaining("briefing")
        if left_b <= 0:
            st.caption("평가용 데모의 Agent 실행 횟수를 모두 사용했습니다. 아래 브리핑은 계속 볼 수 있습니다.")
            return
        st.info(f"평가용 데모: Agent는 **{left_b}회** 실행할 수 있습니다. 가장 최근 리포트 1건을 확인합니다(약 15~30초).")
        n, picked = 1, todo[-1:]
    else:
        n = st.number_input("이번에 확인할 리포트 수(오래된 것부터)", 1, len(todo), min(3, len(todo)))
        picked = todo[:n]
    for r, why in picked:
        st.markdown(f"- {report_line(r)}  \n  <small>{' · '.join(why)}</small>", unsafe_allow_html=True)
    cost, basis = briefing.estimate_cost(n)
    st.caption(f"예상 비용 약 ${cost:.2f} ({basis}) · 모델 {config.LLM_STRONG} · "
               f"리포트당 최대 {briefing.TIME_LIMIT // 60}분, 추가 검색 {briefing.MAX_LOOKUPS}회 이내")
    if not st.button(f"Agent 브리핑 실행 ({n}건, 약 ${cost:.2f})", type="primary"):
        return
    started = None
    if demo.ENABLED:
        ok, started = demo.try_start("briefing")
        if not ok:
            st.warning("데모 Agent 실행 횟수를 모두 사용했습니다.")
            return
    retriever = load_retriever(store.version())
    try:
        _run_briefings(picked, retriever)
    finally:
        if started:
            demo.finish(started)
    st.rerun()


def _run_briefings(picked, retriever):
    from researchmate.agent import briefing
    for r, _ in picked:
        with st.status(f"{r['source_firm']} · {r['title']}", expanded=True) as s:
            res = briefing.brief_report(r["id"], retriever, log=lambda m: s.write(m))
            label = {"briefed": "브리핑 등록", "no_change": "새 내용 없음", "held": "보류", "error": "오류",
                     "skipped": "건너뜀"}.get(res["status"], res["status"])
            s.update(label=f"{label}: {r['title']}", expanded=False,
                     state="error" if res["status"] == "error" else "complete")


def briefing_card(b: dict):
    from researchmate.agent import briefing
    body = b["body"]
    new = b["status"] == "briefed" and not b.get("read_at")
    with st.container(border=True):
        st.markdown(f"#### {b.get('headline') or STATUS_TEXT.get(b['status'], b['status'])}"
                    + (" :blue-background[새 브리핑]" if new else ""))
        st.markdown(report_line(b))
        if b["status"] != "briefed":
            st.caption(f"{STATUS_TEXT.get(b['status'], b['status'])} — {b.get('reason') or ''}")
        else:
            if b.get("relevance"):
                st.markdown(f"**관심 주제와의 관련**: {bold_html(b['relevance'])}", unsafe_allow_html=True)
            if body.get("changes"):
                st.markdown("**달라진 점 · 증권사 간 차이**")
                st.markdown(bold_html("\n".join(f"- {c}" for c in body["changes"])), unsafe_allow_html=True)
            if body.get("evidence"):
                with st.expander(f"근거 {len(body['evidence'])}개"):
                    for e in body["evidence"]:
                        pages = f" · {', '.join(map(str, e['pages']))}쪽" if e.get("pages") else ""
                        link = f" [원문]({e['source_url']})" if e.get("source_url") else ""
                        st.markdown(f"**{e.get('firm')} · {e.get('date')}{pages}** — {e.get('title')}{link}")
                        if e.get("quote"):
                            st.markdown(f"> {e['quote']}")
                        if e.get("point"):
                            st.caption(e["point"])
            if body.get("unverified"):
                st.markdown("**확인되지 않은 부분**")
                st.markdown(bold_html("\n".join(f"- {u}" for u in body["unverified"])), unsafe_allow_html=True)
            if body.get("questions"):
                st.markdown("**이어서 물어볼 질문**")
                for i, q in enumerate(body["questions"]):
                    st.button(q, key=f"bq{b['id']}_{i}", on_click=ask, args=(q,), use_container_width=True)
        c1, c2 = st.columns([1, 3])
        if new:
            c1.button("읽음으로 표시", key=f"read{b['id']}", on_click=briefing.mark_read, args=(b["id"],))
        if b.get("run_id"):
            with c2.expander("Agent 실행 기록"):
                st.caption(fmt_usage(usage.run_summary(b["run_id"])) + f" · 작성 {b['created_at'][:16]}")
                st.dataframe([{"단계": x["step"], "도구": TOOL_TEXT.get(x["tool"], x["tool"]),
                               "입력": (x["input"] or "")[:120], "상태": x["status"],
                               "시간(초)": round(x["seconds"] or 0, 1)} for x in briefing.steps(b["run_id"])],
                             use_container_width=True, hide_index=True)


def page_briefings():
    from researchmate.agent import briefing
    st.title("Agent 브리핑")
    st.caption("관심 주제와 맞는 새 리포트가 오면 Agent가 같은 증권사의 과거 자료와 다른 증권사 자료를 찾아 비교하고, "
               "의미 있는 변화가 있을 때만 근거와 함께 브리핑합니다. 근거는 Agent가 실제로 확인한 리포트·쪽만 인정합니다.")
    with st.expander("새 리포트 확인하기", expanded=not briefing.list_briefings(statuses=None, limit=1)):
        section_run_briefings()
    briefed = briefing.list_briefings()
    others = briefing.list_briefings(statuses=("no_change", "held", "error"))
    t1, t2 = st.tabs([f"브리핑 {len(briefed)}", f"새 내용 없음 · 보류 {len(others)}"])
    with t1:
        if not briefed:
            st.caption("아직 브리핑이 없습니다.")
        for b in briefed:
            briefing_card(b)
    with t2:
        st.caption("Agent가 확인했지만 안내할 만한 변화가 없었거나, 근거가 부족해 보류한 리포트입니다. "
                   "오류가 난 리포트는 다음 실행 때 다시 시도합니다.")
        for b in others:
            briefing_card(b)

# ── 리포트 목록 · 등록 ────────────────────────────────────────────────────────
def existing_report(uploaded) -> dict | None:
    """올린 PDF가 이미 등록된 리포트인지(파일마다 한 번, 비용 없음)."""
    cache = st.session_state.setdefault("existing", {})
    if uploaded.file_id not in cache:
        with st.spinner("이미 등록된 리포트인지 확인하는 중..."), tempfile.TemporaryDirectory() as td:
            p = Path(td) / "upload.pdf"
            p.write_bytes(uploaded.getvalue())
            try:
                cache[uploaded.file_id] = find_existing(p)
            except Exception:  # noqa: BLE001 — 확인 실패 시 등록 단계에서 다시 판별한다
                cache[uploaded.file_id] = None
    return cache[uploaded.file_id]


def extracted_info(uploaded):
    """올린 PDF의 정보 추출(파일마다 한 번). 글자 규칙이 못 찾았거나 의심스러운 칸이 있을 때만
    표지를 Claude Haiku로 읽는다(건당 약 $0.0005, RM_COVER_LLM으로 조절)."""
    cache = st.session_state.setdefault("extracted", {})
    if uploaded.file_id not in cache:
        from researchmate.ingest.extract import extract
        with st.spinner("PDF에서 리포트 정보를 읽는 중..."), tempfile.TemporaryDirectory() as td:
            p = Path(td) / "upload.pdf"
            p.write_bytes(uploaded.getvalue())
            try:
                cache[uploaded.file_id] = extract(p)
            except Exception as e:  # noqa: BLE001 — 추출 실패해도 직접 입력으로 등록할 수 있다
                st.info(f"정보를 자동으로 읽지 못했습니다({type(e).__name__}). 직접 입력하세요.")
                cache[uploaded.file_id] = None
    return cache[uploaded.file_id]


def page_reports():
    st.title("리포트 목록 · 등록")
    if demo.ENABLED:
        st.caption("평가용 데모에서는 리포트 등록을 막아 두었습니다. 등록 과정은 시연 영상에서 볼 수 있습니다.")
    else:
        with st.expander("➕ 리포트 등록", expanded=False):
            _register_form()
    _report_list()


def _register_form():
    """PDF 등록 화면(데모 모드에서는 부르지 않음)."""
    st.caption("공개 페이지에서 직접 내려받은 PDF를 올리면 증권사·산업·발간일·제목을 자동으로 채웁니다. "
               "확인 후 원문 주소를 넣고 등록하면 자동으로 처리됩니다. 자동 수집(크롤링)은 하지 않습니다.")
    pdf = st.file_uploader("PDF", type=["pdf"])
    dup = existing_report(pdf) if pdf is not None else None
    if dup:
        st.info(f"이미 등록된 리포트입니다: {dup['source_firm']} · {dup['report_date']} · {dup['title']}  \n"
                "같은 PDF이거나, 다른 사이트에서 받았지만 본문 글자가 같은 PDF입니다. 다시 등록하지 않습니다(비용 없음).")
    ex = extracted_info(pdf) if pdf is not None and not dup else None
    if ex is not None:
        if ex.cover_used:
            st.caption(f"🖼️ 글자만으로 부족해 표지를 AI로 읽었습니다(Claude Haiku, 약 $0.0005) — {', '.join(ex.cover_reason)}")
        elif config.COVER_LLM != "never":
            st.caption("글자만으로 모든 칸을 찾아 표지 읽기는 생략했습니다(비용 없음).")
        if ex.check:
            st.warning(f"확인 필요: {ex.check_labels()}" + (f" — {' / '.join(ex.notes)}" if ex.notes else ""))
        else:
            st.caption("PDF에서 읽은 정보로 채웠습니다. 맞는지 확인하세요.")
    if not dup:   # 이미 등록된 리포트면 입력 칸을 보여 주지 않는다
        key = (ex and pdf.file_id) or "empty"
        firm_opts = sorted(FIRM_NAMES) + ["직접 입력"]
        ex_firm = ex.source_firm if ex else None
        with st.form(f"register_{key}"):
            c1, c2, c3 = st.columns(3)
            firm = c1.selectbox("증권사", firm_opts, index=firm_opts.index(ex_firm) if ex_firm in FIRM_NAMES
                                else (len(firm_opts) - 1 if ex_firm else 0), key=f"rf_{key}")
            firm_custom = c1.text_input("증권사 이름(직접 입력 시)", value=ex_firm if ex_firm and ex_firm not in FIRM_NAMES else "", key=f"rfc_{key}")
            sector = c2.selectbox("산업", config.SECTORS,
                                  index=config.SECTORS.index(ex.sector) if ex and ex.sector in config.SECTORS else 0, key=f"rs_{key}")
            rd = date.fromisoformat(ex.report_date) if ex and ex.report_date else date.today()
            rdate = c3.date_input("발간일", value=min(rd, date.today()), max_value=date.today(), key=f"rd_{key}")
            title = st.text_input("제목", value=(ex.title or "") if ex else "", key=f"rt_{key}")
            url = st.text_input("원문 주소", placeholder="https://...", key=f"ru_{key}")
            ok = st.form_submit_button("등록", type="primary")
        if ok:
            if pdf is None:
                st.error("PDF를 선택하세요.")
            else:
                with tempfile.TemporaryDirectory() as td:
                    p = Path(td) / "upload.pdf"
                    p.write_bytes(pdf.getvalue())
                    try:
                        r = register_pdf(p, firm_custom if firm == "직접 입력" else firm, sector, rdate.isoformat(),
                                         title, url)
                    except RegistrationError as e:
                        st.error(str(e))
                        r = None
                if r:
                    if r.created:
                        start_processing()
                        st.success("등록했습니다. 백그라운드에서 처리 중입니다(리포트당 수 분).")
                    else:
                        st.info(f"이미 등록된 리포트입니다(같은 PDF이거나 글자가 같은 PDF): {r.report['title']}")


def _report_list():
    c1, c2, c3 = st.columns([1, 1, 2])
    sec = c1.selectbox("산업", ["전체", *config.SECTORS])
    rs = reports(sector=None if sec == "전체" else sec)
    firms = sorted({r["source_firm"] for r in rs})
    fm = c2.selectbox("증권사", ["전체", *firms])
    kw = c3.text_input("제목 검색")
    rs = [r for r in rs if (fm == "전체" or r["source_firm"] == fm) and (not kw or kw in r["title"])]
    st.caption(f"자료 {len(rs)}건 · 발간일 최신순")
    st.dataframe(
        [{"산업": r["sector"], "제목": r["title"], "증권사": r["source_firm"], "발간일": r["report_date"],
          "처리 상태": STATUS_LABEL.get(r["status"], r["status"]), "청크": r["n_chunks"], "원문": r["source_url"]}
         for r in rs],
        use_container_width=True, hide_index=True,
        column_config={"원문": st.column_config.LinkColumn("원문", display_text="보기")})
    failed = [r for r in rs if r["status"] == "failed"]
    pending = [r for r in rs if r["status"] in ("registered", "parsed", "cleaned", "chunked")]
    if failed:
        with st.expander(f"실패 {len(failed)}건"):
            for r in failed:
                st.markdown(f"- {r['title']} — `{r['step']}` 단계: {r['error']}")
    if not demo.ENABLED and (failed or pending) and st.button("대기·실패 리포트 다시 처리"):
        start_processing()
        st.success("처리를 시작했습니다.")


def _interests_form(it):
    with st.form("interests"):
        kw = st.text_input("관심 주제 (쉼표로 구분)", value=", ".join(it.keywords),
                           placeholder="예: HBM, 파운드리, 관세, 전기차, 현대차",
                           help="키워드가 리포트 제목이나 본문에 나오면 관련 리포트로 봅니다. 대소문자·띄어쓰기는 무시합니다.")
        firm_opts = sorted(set(FIRM_NAMES) | set(it.firms))
        firms = st.multiselect("관심 증권사 (선택)", firm_opts, default=it.firms,
                               help="고른 증권사의 리포트는 주제와 상관없이 모아 보여줍니다.")
        sectors = st.multiselect(f"산업 범위 (선택 · 비워 두면 {' · '.join(config.SECTORS)} 전체)", config.SECTORS,
                                 default=it.sectors)
        briefing = st.toggle("관심 주제에 맞는 새 리포트가 등록되면 브리핑 받기", value=it.briefing)
        saved = st.form_submit_button("저장", type="primary")
    if saved:
        try:
            it = interests.save(sectors, firms, interests.parse_keywords(kw), briefing)
            st.success("저장했습니다.")
        except ValueError as e:
            st.error(str(e))
    return it


# ── 관심 주제 설정 ─────────────────────────────────────────────────────────────────
def page_interests():
    st.title("관심 주제 설정")
    st.caption("관심 있는 기업·제품·이슈를 등록하면 대시보드에서 관련 리포트를 모아 보여주고, "
               "새 리포트 브리핑의 대상을 정하는 데 사용합니다.")
    it = interests.get()
    if demo.ENABLED:
        st.info("평가용 데모에서는 관심 주제를 바꿀 수 없습니다. 현재 설정으로 Agent 브리핑이 동작합니다.")
        st.markdown(f"- 관심 주제: **{', '.join(it.keywords) or '-'}**  \n"
                    f"- 산업 범위: {', '.join(it.sectors) or '전체'} · 관심 증권사: {', '.join(it.firms) or '-'}  \n"
                    f"- 브리핑 받기: {'켜짐' if it.briefing else '꺼짐'}")
    else:
        it = _interests_form(it)

    st.subheader("관심 주제와 맞는 리포트")
    ms = interests.matching_reports(it)
    if it.empty:
        st.caption("등록된 관심 주제가 없습니다.")
    elif not ms:
        st.caption("맞는 리포트가 없습니다.")
    else:
        st.dataframe([{"새 리포트": "🆕" if r["new"] else "", "산업": r["sector"], "제목": r["title"],
                       "증권사": r["source_firm"], "발간일": r["report_date"], "맞는 이유": " · ".join(r["reasons"]),
                       "원문": r["source_url"]} for r in ms],
                     use_container_width=True, hide_index=True,
                     column_config={"원문": st.column_config.LinkColumn("원문", display_text="보기")})


{"대시보드": page_dashboard, "질문 · 분석": page_qa, "Agent 브리핑": page_briefings, "리포트 목록 · 등록": page_reports,
 "관심 주제 설정": page_interests}[page]()

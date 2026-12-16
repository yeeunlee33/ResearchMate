import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

for f in ["C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf"]:
    font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = "Malgun Gothic"

W, H = 19.2, 10.8
fig = plt.figure(figsize=(W, H), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

INK, MUTED, LINE = "#1f2328", "#57606a", "#d0d7de"
C = {"ingest": ("#e8f1fb", "#2f6fb3"), "rag": ("#eaf6ee", "#2e7d4f"), "agent": ("#fbf1e6", "#b26a1f"),
     "store": ("#f3f0fa", "#6b52a3"), "ui": ("#f6f8fa", "#57606a")}


def box(x, y, w, h, kind, title, lines=(), tsize=15, lsize=11.5):
    fill, edge = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fill, ec=edge, lw=1.6))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=tsize, weight="bold", color=edge)
    for i, l in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.72 - i * 0.33, l, ha="center", va="top", fontsize=lsize, color=INK)


def arrow(x1, y1, x2, y2, color=MUTED, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=16,
                                 lw=1.6, color=color, linestyle=ls))


def band(y, h, label, kind):
    fill, edge = C[kind]
    ax.text(0.35, y + h / 2, label, ha="center", va="center", rotation=90, fontsize=14, weight="bold", color=edge)


ax.text(0.35, 10.35, "ResearchMate 시스템 구성", fontsize=26, weight="bold", color=INK, va="center")
ax.text(19.0, 10.35, "검색·임베딩은 내 컴퓨터에서 실행(무료) · LLM 호출만 유료(Anthropic API)",
        fontsize=13, color=MUTED, ha="right", va="center")

# ── 1. 수집·처리 파이프라인 ──
y1, h1 = 7.3, 2.45
band(y1, h1, "① 리포트 처리", "ingest")
xs, w, gap = 0.75, 3.35, 0.32
steps = [
    ("등록·정보 추출", ["PDF 직접 다운로드(네이버·한경)", "증권사·날짜·제목: 글자 규칙", "의심될 때만 Claude Haiku 표지 읽기", "글자 기준 중복 판별"]),
    ("파싱", ["Docling (표 구조 인식)", "쪽·표·그림 위치 보존", "PyMuPDF (글자 추출·확인)"]),
    ("정제", ["머리글·쪽번호 제거", "법적 고지·반복 문구 제거"]),
    ("청킹", ["문서 구조 기준, 최대 800자", "표는 따로 + 머리줄 반복", "[증권사|날짜|제목|섹션] 머리말"]),
    ("색인", ["KURE-v1 임베딩 (ONNX, CPU)", "Kiwi 형태소 + BM25 단어", "ChromaDB에 저장"]),
]
for i, (t, ls) in enumerate(steps):
    x = xs + i * (w + gap)
    box(x, y1, w, h1, "ingest", t, ls)
    if i:
        arrow(x - gap + 0.02, y1 + h1 / 2, x - 0.02, y1 + h1 / 2, C["ingest"][1])
ax.text(xs, y1 - 0.12, "처리 상태: registered → parsed → cleaned → chunked → indexed (실패하면 그 단계부터 다시)",
        fontsize=11.5, color=MUTED, va="top")

# ── 저장소 ──
ys, hs = 5.55, 1.15
band(ys, hs, "저장", "store")
stores = [("SQLite", "리포트 정보 · 처리 상태 · 브리핑 · 비용 기록"),
          ("ChromaDB", "청크 3,680개 · 벡터(1024차원) · 메타데이터"),
          ("파일", "원본 PDF · 파싱/정제/청크 결과 (재배포 안 함)")]
sw = (W - 0.75 - 0.35 - 2 * 0.4) / 3
for i, (t, d) in enumerate(stores):
    x = 0.75 + i * (sw + 0.4)
    box(x, ys, sw, hs, "store", t, [d], tsize=14, lsize=12)
xi = xs + 4 * (w + gap) + w / 2; xc = 0.75 + 1 * (sw + 0.4) + sw / 2; ym = ys + hs + 0.28
ax.plot([xi, xi, xc], [y1 - 0.03, ym, ym], color=C["store"][1], lw=1.6)
arrow(xc, ym, xc, ys + hs + 0.03, C["store"][1])

# ── 2. 질의응답(RAG) ──
y2, h2 = 2.85, 2.2
band(y2, h2, "② 질의응답", "rag")
rag = [
    ("질문", ["Streamlit 화면", "투자 권유 요청은 차단"]),
    ("질문 분석", ["Claude Haiku", "유형 7가지 · 산업·기간·증권사", "검색 문장 3개 생성"]),
    ("하이브리드 검색", ["범위 필터 → 벡터 0.8 + BM25 0.2", "점수 결합(min-max)", "선택: bge 재정렬 모델"]),
    ("답변 작성", ["Claude Sonnet", "찾은 근거만 사용", "없으면 '확인할 수 없음'"]),
    ("출처 표시", ["증권사 · 발간일 · 쪽", "근거 구간 원문", "원문 링크"]),
]
for i, (t, ls) in enumerate(rag):
    x = xs + i * (w + gap)
    box(x, y2, w, h2, "rag", t, ls)
    if i:
        arrow(x - gap + 0.02, y2 + h2 / 2, x - 0.02, y2 + h2 / 2, C["rag"][1])
xr = xs + 2 * (w + gap) + w / 2
arrow(xr, ys - 0.03, xr, y2 + h2 + 0.03, C["store"][1], style="<|-|>")

# ── 3. Agent ──
y3, h3 = 0.35, 2.05
band(y3, h3, "③ Agent", "agent")
box(xs, y3, w, h3, "agent", "관심 주제", ["키워드 · 관심 증권사", "새 리포트와 자동 매칭"])
aw = 2 * w + gap
box(xs + (w + gap), y3, aw + (w + gap), h3, "agent", "Agent 브리핑 (Claude tool use)",
    ["도구: 새 리포트 목록 · 검색 · 근거 구간 · 과거 브리핑 · 저장",
     "상한: 조회 8회 · 12턴 · 240초 · 실행 전 예상 비용 표시",
     "근거 없는 내용은 '확인되지 않은 부분'으로 분리"])
box(xs + 4 * (w + gap), y3, w, h3, "agent", "브리핑 카드", ["달라진 점 · 증권사 간 차이", "추천 질문 → 질의응답"])
arrow(xs + w + 0.02, y3 + h3 / 2, xs + w + gap - 0.02, y3 + h3 / 2, C["agent"][1])
arrow(xs + 4 * (w + gap) - gap + 0.02, y3 + h3 / 2, xs + 4 * (w + gap) - 0.02, y3 + h3 / 2, C["agent"][1])
xa = xs + 2 * (w + gap) + w / 2
arrow(xa - 1.2, y2 - 0.03, xa - 1.2, y3 + h3 + 0.03, C["agent"][1], style="<|-", ls="--")
ax.text(xa - 1.05, (y2 + y3 + h3) / 2, "같은 검색 사용", fontsize=11, color=C["agent"][1], va="center")
xb = xs + 4 * (w + gap) + w / 2
arrow(xb, y3 + h3 + 0.03, xb, y2 - 0.03, C["agent"][1], ls="--")

out = sys.argv[1]
fig.savefig(out, dpi=100)
print("saved", out)

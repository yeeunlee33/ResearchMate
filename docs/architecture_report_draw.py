"""최종보고서용 구성도: 글자를 크게, 칸마다 핵심 2줄만 (A4 폭에서 읽히도록)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

for f in ["C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf"]:
    font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = "Malgun Gothic"

W, H = 12.0, 6.95
fig = plt.figure(figsize=(W, H), dpi=200)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
INK, MUTED = "#1f2328", "#57606a"
C = {"ingest": ("#e8f1fb", "#2f6fb3"), "rag": ("#eaf6ee", "#2e7d4f"), "agent": ("#fbf1e6", "#b26a1f"),
     "store": ("#f3f0fa", "#6b52a3")}


def box(x, y, w, h, kind, title, lines=(), ts=15, ls=12.5):
    fill, edge = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fill, ec=edge, lw=1.6))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=ts, weight="bold", color=edge)
    for i, l in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.62 - i * 0.34, l, ha="center", va="top", fontsize=ls, color=INK)


def arrow(x1, y1, x2, y2, color, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=15, lw=1.6, color=color, linestyle=ls))


def label(y, h, t, kind):
    ax.text(0.22, y + h / 2, t, ha="center", va="center", rotation=90, fontsize=14, weight="bold", color=C[kind][1])


x0, gap = 0.48, 0.2
w = (W - x0 - 0.1 - 4 * gap) / 5

def row(y, h, kind, items):
    for i, (t, ls) in enumerate(items):
        x = x0 + i * (w + gap)
        box(x, y, w, h, kind, t, ls)
        if i:
            arrow(x - gap + 0.01, y + h / 2, x - 0.01, y + h / 2, C[kind][1])

y1, h1 = 5.4, 1.4
label(y1, h1, "① 리포트 처리", "ingest")
row(y1, h1, "ingest", [("등록", ["정보 자동 추출", "중복 판별"]), ("파싱", ["Docling", "표 구조 인식"]),
                       ("정제", ["머리글·고지", "제거"]), ("청킹", ["구조 기준", "최대 800자"]),
                       ("색인", ["KURE-v1 임베딩", "+ BM25"])])

ys, hs = 4.0, 0.95
label(ys, hs, "저장", "store")
sw = (W - x0 - 0.1 - 2 * gap) / 3
for i, (t, dsc) in enumerate([("SQLite", "리포트 정보·상태·비용"), ("ChromaDB", "청크·벡터"), ("파일", "원본 PDF·중간 결과")]):
    box(x0 + i * (sw + gap), ys, sw, hs, "store", t, [dsc], ts=14, ls=12.5)
xi = x0 + 4 * (w + gap) + w / 2; xc = x0 + (sw + gap) + sw / 2; ym = ys + hs + 0.22
ax.plot([xi, xi, xc], [y1 - 0.02, ym, ym], color=C["store"][1], lw=1.6)
arrow(xc, ym, xc, ys + hs + 0.02, C["store"][1])

y2, h2 = 2.1, 1.4
label(y2, h2, "② 질의응답", "rag")
row(y2, h2, "rag", [("질문", ["Streamlit", "웹 화면"]), ("질문 분석", ["Claude Haiku", "유형·범위 파악"]),
                    ("하이브리드 검색", ["벡터 + BM25", "범위 필터"]), ("답변 작성", ["Claude Sonnet", "근거만 사용"]),
                    ("출처 표시", ["증권사·날짜·쪽", "원문 링크"])])
xr = x0 + 2 * (w + gap) + w / 2
arrow(xr, ys - 0.02, xr, y2 + h2 + 0.02, C["store"][1], style="<|-|>")

y3, h3 = 0.15, 1.4
label(y3, h3, "③ Agent", "agent")
box(x0, y3, w, h3, "agent", "관심 주제", ["키워드·증권사", "새 리포트 매칭"])
box(x0 + (w + gap), y3, 3 * w + 2 * gap, h3, "agent", "Agent 브리핑 (Claude tool use)",
    ["도구 6개: 새 리포트·검색·근거·과거 브리핑·저장", "조회·턴·시간 상한, 실행 전 예상 비용"])
box(x0 + 4 * (w + gap), y3, w, h3, "agent", "브리핑", ["달라진 점", "추천 질문"])
arrow(x0 + w + 0.01, y3 + h3 / 2, x0 + w + gap - 0.01, y3 + h3 / 2, C["agent"][1])
arrow(x0 + 4 * (w + gap) - gap + 0.01, y3 + h3 / 2, x0 + 4 * (w + gap) - 0.01, y3 + h3 / 2, C["agent"][1])
arrow(xr, y3 + h3 + 0.02, xr, y2 - 0.02, C["agent"][1], ls="--")
ax.text(xr + 0.12, (y2 + y3 + h3) / 2, "같은 검색 사용", fontsize=12, color=C["agent"][1], va="center")

fig.savefig(sys.argv[1], dpi=200)
print("saved", sys.argv[1])

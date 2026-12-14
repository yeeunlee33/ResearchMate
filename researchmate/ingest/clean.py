"""정제 단계: Docling 문서 → 블록 목록(heading / text / table / chart).

원칙
  1. 표와 숫자는 지우지 않는다. 증권사 리포트의 핵심 근거가 표(실적 추정, 목표주가 산출)에 있다.
  2. 지우는 규칙은 데이터에서 찾는다(레이아웃 라벨, 리포트 간 반복 빈도).
  3. 지울 때는 이유를 남긴다(removed).

처리
  1. Docling 읽기 순서대로 블록을 만든다. 머리글·바닥글은 Docling이 furniture로 분류해 이미 빠져 있다.
     블록마다 쪽 번호와 소속 제목(section)을 남긴다(출처 표시에 쪽 번호를 쓴다).
  2. 표: 캡션(Docling 연결값, 없으면 바로 앞 짧은 제목 줄)과 출처(바로 뒤 '자료:', '주:' 줄)를 붙인다.
     구조가 의심스러운 표(tables.py)는 PDF 원문을 줄 단위로 꺼내 넣는다.
  3. 차트: 캡션 + 그래프 속 글자(제목·범례·단위·값). 같은 간격으로 이어지는 숫자(축 눈금)는 뺀다.
  4. 2단 편집 쪽에서 좌우 단을 줄마다 번갈아 읽은 구간은 단 순서로 다시 줄 세운다(_fix_two_column).
  5. 기사 링크 주소는 지운다('자료: https://…' 출처 줄은 남김). 같은 제목이 연달아 나오면 하나로.
  6. 법적 고지·애널리스트 연락처 제거(remove_boilerplate).
     - 법적 고지 문장 = (3개 이상 리포트에 똑같이 나온 문장 AND 법적 단어) 또는 (고지에만 나오는 강한 단어, 40자 이상)
     - 반복 횟수는 SQLite에 누적한다. 등록 초기에는 반복이 적어 덜 지워질 수 있으므로
       리포트가 쌓인 뒤 `pipeline --reclean`으로 다시 정제할 수 있다.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf

from .. import config, db
from .tables import column_shift

BOILER_MIN_REPORTS = 3
BOILER_MIN_CHARS = 10
BOILER_SHARE = 0.7       # 블록 글자 중 법적 고지 문장 비율이 이 이상이면 블록을 지운다
LEGAL_MIN_CHARS = 40     # 넓은 법적 단어만 걸린 문장은 이 길이 이상일 때만 지운다('목표주가 산출' 같은 제목 보호)
CONTACT_MAX_CHARS = 120

LEGAL = re.compile(
    r"당사|본\s*(자료|조사|보고서)|동\s*자료|이\s*자료|조사\s*분석|조사자료|사전\s*제공|보유하고\s*있지|보유\s*하고\s*있지"
    r"|복제|배포|전재|저작권|법적\s*책임|투자\s*의견|투자\s*등급|목표\s*주가|이해\s*관계|확인합니다|신뢰할\s*(만한|수)"
    r"|정확성|완전성|유가증권\s*발행|계열회사|사칭|투자\s*판단|최종\s*책임|compliance|disclaimer|disclosure",
    re.I)
# 투자의견 기준 설명('BUY(매수): 목표주가가 현주가 대비 15% 이상 상승여력'). 등급 뒤에 ':' 또는 '_'가 와야 한다
RATING_DEF = re.compile(
    r"(buy|hold|sell|overweight|underweight|neutral|outperform|marketperform|underperform|reduce|매수|중립|매도|비중\s*(확대|축소))"
    r"\s*(\([^)]{1,12}\))?\s*[:：_].{0,40}(상승|하락|수익률|대비|예상|기대|%)", re.I)
# 고지에만 나오는 단어. '투자의견 매수, 목표주가 상향' 같은 본문 핵심 문장에는 나오지 않는 것만 둔다
LEGAL_STRONG = re.compile(
    r"사전\s*제공|보유하고\s*있지|이상\s*보유|이해\s*관계|부당한\s*압력|간섭\s*없이|복제|배포|전재|저작권|법적\s*책임"
    r"|정확성|완전성|유가증권\s*발행|계열회사|사칭|확인합니다|확인함|신의\s*성실|투자\s*등급\s*비율|의견\s*비율",
    re.I)
# 링크 주소: http(s)://… 또는 소문자 도메인/경로('vo.la/t2W6pGZ'). 'EV/EBITDA', '3/27'은 점이 없어 안 걸린다
URL = re.compile(r"https?://[^\s)\]>]+|\b(?:[a-z0-9-]+\.)+[a-z]{2,}/[A-Za-z0-9_\-]+")
CONTACT = re.compile(r"[\w.\-]+@[\w\-]+\.[\w.]+|\b0\d{1,2}[)\-.\s]\s*\d{3,4}[\-.\s]\d{4}\b")
SOURCE = re.compile(r"^\s*[\[(]?\s*(자료|출처|source|주|note|단위)\s*[:：)\]]", re.I)
LETTER = re.compile(r"[가-힣A-Za-z]")
NUMERIC_ONLY = re.compile(r"[\d\s,.\-+%()/'~:=×$]+")
DATE_TOKEN = re.compile(r"'?\d{2}([./]\d{1,2})?|\d{4}[EF]?|\d[QH]\d{2}|\d{1,2}[QH]")


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def exact_key(s: str) -> str:
    """반복을 셀 때 쓰는 문장 키: 앞머리 기호만 뗀 것"""
    return re.sub(r"^[^0-9A-Za-z가-힣]+", "", norm(s))


def masked_key(s: str) -> str:
    """숫자까지 가린 키: 날짜만 다른 고지를 한 문장으로 센다"""
    return re.sub(r"\d+", "#", exact_key(s))


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


# ── 차트 축 눈금 ─────────────────────────────────────────────────────────────
def _num(tok: str):
    try:
        return float(tok.replace(",", "").replace("%", "").replace("$", "").strip("()+"))
    except ValueError:
        return None


def _arith(vals) -> bool:
    if len(vals) < 3 or any(v is None for v in vals):
        return False
    d = vals[1] - vals[0]
    return d != 0 and all(abs((b - a) - d) <= abs(d) * 0.01 + 1e-9 for a, b in zip(vals, vals[1:]))


def axis_ticks(items: list[tuple[int, str]]) -> set[int]:
    """그래프 속 숫자 글자 중 축 눈금 위치. 같은 간격으로 3개 이상 이어지는 숫자(1,000 / 1,200 / 1,400)
    또는 날짜 축 묶음('17 18 19 20'). 그 밖의 숫자(막대 위 값)는 실제 값이라 남긴다."""
    ticks: set[int] = set()
    single = [(i, _num(s)) for i, s in items if len(s.split()) == 1]
    for i, s in items:
        toks = s.split()
        if len(toks) >= 3 and (all(DATE_TOKEN.fullmatch(t) for t in toks) or _arith([_num(t) for t in toks])):
            ticks.add(i)
    k = 0
    while k < len(single):
        j = k + 2   # 등차 판정은 숫자 3개부터 가능하다
        while j < len(single) and _arith([v for _, v in single[k:j + 1]]):
            j += 1
        if j - k >= 3:
            ticks.update(i for i, _ in single[k:j])
            k = j
        else:
            k += 1
    return ticks


# ── Docling 문서 → 블록 ──────────────────────────────────────────────────────
def _resolve(doc: dict, ref: str):
    _, kind, idx = ref.split("/")
    return kind, doc[kind][int(idx)]


def _table_markdown(t: dict) -> str:
    grid = t["data"].get("grid") or []
    rows = [[re.sub(r"\s*\n\s*", " ", c.get("text", "")).replace("|", "/").strip() for c in row] for row in grid]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def _line_text(pdf, doc: dict, t: dict) -> str:
    """구조 불확실 표: 표 영역의 PDF 원문 글자를 인쇄된 줄 순서대로 꺼낸다(칸 구분 없음, 값은 원문 그대로)."""
    pv = t["prov"][0]
    h = doc["pages"][str(pv["page_no"])]["size"]["height"]
    b = pv["bbox"]
    rect = pymupdf.Rect(b["l"] - 1, h - b["t"] - 1, b["r"] + 1, h - b["b"] + 1)
    words = sorted(pdf[pv["page_no"] - 1].get_text("words", clip=rect), key=lambda w: (w[1] + w[3]) / 2)
    lines, cur, y = [], [], None
    for w in words:
        yc = (w[1] + w[3]) / 2
        if cur and abs(yc - y) > 3:
            lines.append(cur)
            cur = []
        cur.append(w)
        y = yc if len(cur) == 1 else y
    if cur:
        lines.append(cur)
    return "\n".join(" ".join(w[4] for w in sorted(l, key=lambda w: w[0])) for l in lines)


def _page(item: dict):
    return item["prov"][0]["page_no"] if item.get("prov") else None


def build_blocks(doc: dict, pdf) -> tuple[list[dict], list[dict]]:
    """Docling 문서 dict + 원본 PDF → (blocks, removed). 법적 고지 제거 전 단계."""
    flags = {f["table"]: f for f in column_shift(doc)}
    blocks: list[dict] = []
    removed: list[dict] = []
    consumed: set[str] = set()
    section = None

    def text_block(item, label):
        nonlocal section
        txt = item["text"].strip()
        if not txt:
            return
        pg = _page(item)
        urls = [] if SOURCE.match(txt) else URL.findall(txt)
        if urls:
            txt = re.sub(r"\(\s*\)|\[\s*\]", "", URL.sub("", txt)).strip(" \t-–·|")
            removed.append({"reason": "url", "page": pg, "text": " ".join(urls)})
            if not LETTER.search(txt):
                return
        if label == "section_header":
            if blocks and blocks[-1]["type"] == "heading" and norm(blocks[-1]["text"]) == norm(txt):
                removed.append({"reason": "duplicate_heading", "page": pg, "text": txt})
                return
            section = txt
            blocks.append({"type": "heading", "page": pg, "section": section, "text": txt, "label": label})
            return
        prev = blocks[-1] if blocks else None
        if prev and prev["type"] in ("table", "chart") and prev["page"] == pg and SOURCE.match(txt):
            prev["source"] = (prev.get("source", "") + "\n" + txt).strip()
            return
        if label == "list_item":
            txt = "- " + txt.lstrip("-•·ㆍ ").strip()
        blocks.append({"type": "text", "page": pg, "section": section, "text": txt, "label": label})

    def take_caption(item, pg):
        caps = []
        for c in item.get("captions", []):
            consumed.add(c["$ref"])
            caps.append(_resolve(doc, c["$ref"])[1]["text"].strip())
        # Docling이 캡션을 연결하지 못한 경우: 같은 쪽 바로 앞의 caption 블록이나 짧은 제목줄(문장이 아닌 80자 이하)
        if not caps and blocks and blocks[-1]["type"] == "text" and blocks[-1]["page"] == pg:
            p = blocks[-1]
            if p["label"] == "caption" or (p["label"] == "text" and len(p["text"]) <= 80
                                           and not re.search(r"[다요]\.?\s*$", p["text"])):
                caps.append(blocks.pop()["text"])
        for f in item.get("footnotes", []):
            consumed.add(f["$ref"])
        notes = "\n".join(_resolve(doc, f["$ref"])[1]["text"].strip() for f in item.get("footnotes", []))
        return " ".join(caps), notes

    def walk(ref):
        if ref in consumed:
            return
        kind, item = _resolve(doc, ref)
        if item.get("content_layer") == "furniture":
            return
        if kind == "texts":
            if item.get("parent", {}).get("$ref", "").startswith("#/pictures"):
                return
            text_block(item, item["label"])
        elif kind == "tables":
            ti = int(ref.split("/")[-1])
            pg = _page(item)
            cap, src = take_caption(item, pg)
            f = flags.get(ti, {})
            uncertain = bool(f.get("suspect")) or f.get("collapsed", False)
            body = _line_text(pdf, doc, item) if uncertain and item.get("prov") else _table_markdown(item)
            if not body.strip() and item.get("prov"):
                body, uncertain = _line_text(pdf, doc, item), True   # 표 영역은 찾았는데 칸이 빈 경우
            if not body.strip():
                removed.append({"reason": "empty_table", "page": pg, "text": cap})
                return
            blk = {"type": "table", "page": pg, "section": section, "caption": cap, "text": body,
                   "flags": ["structure_uncertain"] if uncertain else []}
            if src:
                blk["source"] = src
            blocks.append(blk)
        elif kind == "pictures":
            pg = _page(item)
            cap, src = take_caption(item, pg)
            items = []
            for c in item.get("children", []):
                k2, t = _resolve(doc, c["$ref"])
                if k2 == "texts" and c["$ref"] not in consumed and t["text"].strip():
                    items.append(t["text"].strip())
            numeric = [(i, s) for i, s in enumerate(items) if NUMERIC_ONLY.fullmatch(s) and not LETTER.search(s)]
            ticks = axis_ticks(numeric)
            numeric_idx = {i for i, _ in numeric}
            words, values, seen = [], [], set()
            for i, s in enumerate(items):
                if i in ticks:
                    continue
                if i in numeric_idx:
                    values.append(s)
                elif norm(s) not in seen:
                    seen.add(norm(s))
                    words.append(s)
            if ticks:
                removed.append({"reason": "chart_axis_ticks", "page": pg, "count": len(ticks)})
            if not cap and not words and not values:
                return
            body = " / ".join(words)
            if values:
                body = (body + "\n" if body else "") + "그래프 수치: " + " ".join(values)
            blk = {"type": "chart", "page": pg, "section": section, "caption": cap, "text": body, "flags": []}
            if src:
                blk["source"] = src
            blocks.append(blk)

    leaves: list[str] = []

    def collect(ref):
        kind, item = _resolve(doc, ref)
        if kind == "groups" and item.get("content_layer") != "furniture":
            for c in item["children"]:
                collect(c["$ref"])
        else:
            leaves.append(ref)

    for c in doc["body"]["children"]:
        collect(c["$ref"])
    for ref in _fix_two_column(doc, leaves, removed):
        walk(ref)
    return blocks, removed


ZIGZAG_MIN_CHARS = 25     # 이 길이 이상인 문장끼리 좌우로 번갈아야 지그재그로 센다
ZIGZAG_MIN_COUNT = 2      # 한 구간에서 지그재그가 이 횟수 이상이면 단 순서로 다시 줄 세운다
COLUMN_WIDTH_RATIO = 0.6  # 왼쪽·오른쪽 단 폭(중앙값) 비율이 이 이상이어야 2단으로 본다


def _fix_two_column(doc: dict, refs: list[str], removed: list[dict]) -> list[str]:
    """2단 편집 쪽에서 왼쪽·오른쪽 단을 줄마다 번갈아 읽은 구간을 단 순서(왼쪽 단 → 오른쪽 단)로 바로잡는다.
    구간 = 같은 쪽에서 연달아 나오는 '한 단 폭(쪽 폭 55% 미만)' 블록. 표·전체 폭 글이 나오면 끊긴다.
    '왼쪽 좁은 요약 + 오른쪽 넓은 본문'처럼 폭이 다른 배치는 번갈아 읽는 게 맞으므로 건드리지 않는다."""
    def info(ref):
        kind, it = _resolve(doc, ref)
        if it.get("content_layer") == "furniture" or not it.get("prov") or not (
                (kind == "texts" and it["label"] in ("text", "list_item", "section_header")) or kind == "pictures"):
            return None
        p = it["prov"][0]
        b, w = p["bbox"], doc["pages"][str(p["page_no"])]["size"]["width"]
        if b["r"] - b["l"] >= 0.55 * w:
            return None
        txt = URL.sub("", it.get("text", "")).strip() if kind == "texts" else ""
        return {"page": p["page_no"], "left": (b["l"] + b["r"]) / 2 < w / 2, "top": b["t"], "yc": (b["t"] + b["b"]) / 2,
                "w": b["r"] - b["l"], "h": abs(b["t"] - b["b"]),
                "long": len(txt) >= ZIGZAG_MIN_CHARS and not SOURCE.match(txt)}

    out: list[str] = []
    run: list[tuple[str, dict]] = []

    def flush():
        I = [x for _, x in run]
        zig = sum(1 for a, b, c in zip(I, I[1:], I[2:])
                  if a["long"] and b["long"] and c["long"] and a["left"] != b["left"] and a["left"] == c["left"]
                  and abs(a["yc"] - b["yc"]) < max(a["h"], b["h"]) * 1.5 + 2)
        wl = sorted(x["w"] for x in I if x["left"] and x["long"])
        wr = sorted(x["w"] for x in I if not x["left"] and x["long"])
        similar = bool(wl and wr) and (min(wl[len(wl) // 2], wr[len(wr) // 2])
                                       / max(wl[len(wl) // 2], wr[len(wr) // 2]) >= COLUMN_WIDTH_RATIO)
        if zig >= ZIGZAG_MIN_COUNT and similar:
            ys = lambda left: [x["yc"] for x in I if x["left"] == left]
            top = min(max(ys(True)), max(ys(False))) + 2
            bottom = max(min(ys(True)), min(ys(False))) - 2
            above = [t for t in run if t[1]["yc"] > top]
            below = [t for t in run if t[1]["yc"] < bottom]
            middle = [t for t in run if bottom <= t[1]["yc"] <= top]
            out.extend([r for r, _ in above]
                       + [r for r, _ in sorted(middle, key=lambda t: (not t[1]["left"], -t[1]["top"]))]
                       + [r for r, _ in below])
            removed.append({"reason": "two_column_reordered", "page": I[0]["page"], "count": len(run), "zigzags": zig})
        else:
            out.extend(r for r, _ in run)
        run.clear()

    for ref in refs:
        x = info(ref)
        if x is None or (run and run[-1][1]["page"] != x["page"]):
            if run:
                flush()
        if x is None:
            out.append(ref)
        else:
            run.append((ref, x))
    if run:
        flush()
    return out


# ── 법적 고지 제거 ───────────────────────────────────────────────────────────
def _is_legal(k: str) -> bool:
    return bool(LEGAL_STRONG.search(k) or RATING_DEF.search(k) or (LEGAL.search(k) and len(k) >= LEGAL_MIN_CHARS))


def sentence_keys(blocks: list[dict]) -> set[str]:
    keys = set()
    for b in blocks:
        if b["type"] in ("text", "heading"):
            for s in sentences(b["text"]):
                for k in (f"e:{exact_key(s)}", f"m:{masked_key(s)}"):
                    if len(k) - 2 >= BOILER_MIN_CHARS:
                        keys.add(k)
    return keys


def is_boiler_sentence(s: str, counts: dict[str, int]) -> bool:
    e, m = exact_key(s), masked_key(s)
    if counts.get(f"e:{e}", 0) >= BOILER_MIN_REPORTS and _is_legal(e):
        return True
    if counts.get(f"m:{m}", 0) >= BOILER_MIN_REPORTS and LEGAL_STRONG.search(e):
        return True
    return bool(LEGAL_STRONG.search(e) and len(e) >= LEGAL_MIN_CHARS)   # 반복이 쌓이기 전에도 지우는 강한 고지


def remove_boilerplate(blocks: list[dict], counts: dict[str, int]) -> tuple[list[dict], list[dict]]:
    keep, removed = [], []
    for b in blocks:
        if b["type"] in ("text", "heading"):
            ss = sentences(b["text"])
            total = sum(len(norm(s)) for s in ss) or 1
            hit = sum(len(norm(s)) for s in ss if is_boiler_sentence(s, counts))
            if hit / total >= BOILER_SHARE:
                removed.append({"reason": "legal_boilerplate", "page": b["page"], "text": b["text"][:300]})
                continue
            if b["type"] == "text" and CONTACT.search(b["text"]) and len(b["text"]) < CONTACT_MAX_CHARS:
                removed.append({"reason": "analyst_contact", "page": b["page"], "text": b["text"]})
                continue
        keep.append(b)
    return keep, removed


# ── 단계 실행 ────────────────────────────────────────────────────────────────
def clean_path(report_id: str) -> Path:
    return config.CLEAN_DIR / f"{report_id}.json"


def clean(con, report: dict, doc: dict) -> dict:
    """리포트 1건 정제. 결과는 data/clean/<id>.json에 저장하고 요약을 돌려준다."""
    with pymupdf.open(report["pdf_path"]) as pdf:
        blocks, removed = build_blocks(doc, pdf)
    keys = sentence_keys(blocks)
    db.remove_sentence_keys(con, report["id"])
    db.add_sentence_keys(con, report["id"], keys)
    blocks, removed2 = remove_boilerplate(blocks, db.sentence_report_counts(con, keys))
    removed += removed2
    out = {k: report[k] for k in ("id", "source_firm", "sector", "report_date", "title", "source_url", "filename")}
    out.update(blocks=blocks, removed=removed)
    config.CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    clean_path(report["id"]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    kinds: dict[str, int] = {}
    for b in blocks:
        kinds[b["type"]] = kinds.get(b["type"], 0) + 1
    return {"blocks": kinds, "removed": len(removed)}


def load(report_id: str) -> dict:
    return json.loads(clean_path(report_id).read_text(encoding="utf-8"))

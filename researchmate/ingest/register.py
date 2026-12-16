"""리포트 등록.

자동 수집(크롤링)은 하지 않는다. 주요 리포트 게시 사이트의 robots.txt가 자동 수집을 허용하지 않기 때문이다.
사용자가 공개 페이지에서 직접 내려받은 PDF를 원문 주소·증권사·산업·발간일·제목과 함께 등록하면,
이후 처리(pipeline.py)는 자동으로 진행된다.

등록 방법
  1) 화면(리포트 목록 → 리포트 등록)
  2) 받은 편지함 폴더: data/inbox/에 PDF를 넣고(원문 주소 목록 urls.txt는 선택)
       uv run python -m researchmate.ingest.register --inbox --urls urls.txt
     manifest.csv에 없는 PDF는 증권사·산업·발간일·제목을 자동 추출해(extract.py) manifest에 줄을 추가하고,
     확인할 칸이 없는 줄은 바로 등록한다. 확인할 칸은 check 열에 적힌다 → 고친 뒤 check를 비우고 다시 실행.
     manifest.csv 열: file,source_firm,sector,report_date,title,source_url,check,note
  3) 한 건씩: uv run python -m researchmate.ingest.register <pdf> --firm 하나증권 --sector 반도체 \
       --date 2026-11-20 --title "..." --url https://...

중복: PDF 파일 해시가 같으면 새로 등록하지 않고 기존 리포트를 돌려준다(파일 이름이 달라도).
파일은 달라도 글자가 같은 PDF(같은 리포트를 다른 사이트에서 받은 경우)도 같은 리포트로 본다(text_fingerprint).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .. import config, db
from ..firms import canonical

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class RegistrationError(ValueError):
    pass


@dataclass
class Registered:
    report_id: str
    created: bool          # False면 같은 내용의 PDF가 이미 있었음
    report: dict


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


_FP_CACHE: dict[tuple[str, int, int], str | None] = {}


def text_fingerprint(path: Path) -> str | None:
    """PDF의 글자(공백 제외)로 만든 해시. 사이트마다 PDF 파일은 조금씩 달라도 글자가 같으면 같은 리포트다.
    글자가 거의 없는 PDF(스캔본)는 판별하지 않는다(None). 등록된 원본은 바뀌지 않으므로
    (경로, 수정 시각, 크기)가 같으면 계산 결과를 다시 쓴다."""
    try:
        st = Path(path).stat()
        key = (str(Path(path).resolve()), st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    if key not in _FP_CACHE:
        _FP_CACHE[key] = _text_fingerprint(path)
    return _FP_CACHE[key]


def _text_fingerprint(path: Path) -> str | None:
    import pymupdf
    try:
        with pymupdf.open(path) as d:
            text = "".join(re.sub(r"\s", "", p.get_text()) for p in d)
    except Exception:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16] if len(text) >= 200 else None


def find_same_text(con, pdf: Path) -> dict | None:
    """글자가 같은 리포트가 이미 등록돼 있으면 돌려준다(중복으로 판정된 리포트는 제외)."""
    fp = text_fingerprint(pdf)
    if fp is None:
        return None
    for r in db.list_reports(con):
        if r["status"] != "duplicate" and Path(r["pdf_path"]).is_file() and text_fingerprint(Path(r["pdf_path"])) == fp:
            return r
    return None


def find_existing(pdf: Path) -> dict | None:
    """이미 등록된 리포트면 그 리포트(같은 PDF 파일이거나 글자가 같은 PDF), 아니면 None.
    등록 화면이 PDF를 올리자마자 정보 추출(표지 읽기) 전에 확인하는 데 쓴다."""
    with db.connect() as con:
        return db.get_report(con, file_hash(Path(pdf))) or find_same_text(con, Path(pdf))


def _safe(s: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", s).strip("_")[:60]


def validate(source_firm: str, sector: str, report_date: str, title: str, source_url: str | None) -> dict:
    sector_n = config.normalize_sector(sector)
    if sector_n not in config.SECTORS:
        raise RegistrationError(f"지원 산업이 아닙니다: {sector!r} (가능: {', '.join(config.SECTORS)})")
    if not DATE_RE.match(report_date or ""):
        raise RegistrationError(f"발간일은 YYYY-MM-DD 형식이어야 합니다: {report_date!r}")
    try:
        d = date.fromisoformat(report_date)
    except ValueError as e:
        raise RegistrationError(f"올바르지 않은 날짜: {report_date!r}") from e
    if d > date.today():
        raise RegistrationError(f"발간일이 오늘 이후입니다: {report_date}")
    if not (source_firm or "").strip():
        raise RegistrationError("증권사를 입력하세요.")
    if not (title or "").strip():
        raise RegistrationError("제목을 입력하세요.")
    if source_url and not re.match(r"^https?://", source_url.strip()):
        raise RegistrationError(f"원문 주소는 http(s)://로 시작해야 합니다: {source_url!r}")
    return {"source_firm": canonical(source_firm), "sector": sector_n, "report_date": report_date,
            "title": title.strip(), "source_url": (source_url or "").strip() or None}


def register_pdf(pdf: Path, source_firm: str, sector: str, report_date: str, title: str,
                 source_url: str | None = None) -> Registered:
    pdf = Path(pdf)
    if not pdf.is_file() or pdf.suffix.lower() != ".pdf":
        raise RegistrationError(f"PDF 파일이 아닙니다: {pdf}")
    with open(pdf, "rb") as f:
        if f.read(5) != b"%PDF-":
            raise RegistrationError(f"PDF 형식이 아닙니다: {pdf.name}")
    meta = validate(source_firm, sector, report_date, title, source_url)
    rid = file_hash(pdf)

    with db.connect() as con:
        existing = db.get_report(con, rid)
        if existing:
            db.log(con, "register", "info", f"이미 등록된 PDF: {pdf.name}", rid)
            return Registered(rid, False, existing)
        same = find_same_text(con, pdf)
        if same:
            db.log(con, "register", "info", f"글자가 같은 리포트가 이미 있음: {pdf.name} → {same['title']}", same["id"])
            return Registered(same["id"], False, same)

        dest_dir = config.REPORTS_DIR / meta["sector"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{meta['report_date']}_{_safe(meta['source_firm'])}_{rid}.pdf"
        dest = dest_dir / filename
        shutil.copy2(pdf, dest)
        db.insert_report(con, id=rid, filename=filename, pdf_path=str(dest), status="registered", **meta)
        db.log(con, "register", "ok", f"{meta['source_firm']} | {meta['title']}", rid)
        return Registered(rid, True, db.get_report(con, rid))


MANIFEST_FIELDS = ["file", "source_firm", "sector", "report_date", "title", "source_url", "check", "note"]


def _read_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_manifest(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _row_from_extract(name: str, e, url: str = "") -> dict:
    return {"file": name, **e.values(), "source_url": url, "check": e.check_labels(),
            "note": " / ".join(e.notes)}


def scan_inbox(inbox: Path | None = None, urls: list[str] | None = None, use_llm: bool | None = None,
               log=lambda m: None) -> list[tuple[str, str]]:
    """manifest에 없는 inbox의 PDF를 찾아 정보를 자동 추출하고 manifest에 줄을 추가한다(등록은 하지 않음).
    urls: 원문 주소 목록. PDF를 받은 순서(파일 수정 시각)대로 짝짓는다. 개수가 다르면 짝짓지 않는다.
    내용이 같은 PDF가 이미 등록됐거나 이번에 두 번 받은 경우는 추가하지 않는다."""
    from .extract import extract
    inbox = Path(inbox or config.INBOX_DIR)
    manifest = inbox / "manifest.csv"
    rows = _read_manifest(manifest)
    listed = {r.get("file") for r in rows}
    new = sorted((p for p in inbox.glob("*.pdf") if p.name not in listed), key=lambda p: p.stat().st_mtime)
    results: list[tuple[str, str]] = []
    if not new:
        return results
    if urls and len(urls) != len(new):
        results.append(("", f"원문 주소 {len(urls)}개와 새 PDF {len(new)}개의 수가 달라 주소를 짝짓지 않았습니다"))
        urls = None
    seen: dict[str, str] = {}
    with db.connect() as con:
        for i, pdf in enumerate(new):
            h = file_hash(pdf)
            old = db.get_report(con, h)
            if old:
                results.append((pdf.name, f"이미 등록된 리포트와 같은 PDF입니다: {old['source_firm']} {old['title']}"))
                continue
            if h in seen:
                results.append((pdf.name, f"{seen[h]}와 같은 PDF입니다(중복 다운로드)"))
                continue
            same = find_same_text(con, pdf)
            if same:
                results.append((pdf.name, f"이미 등록된 리포트와 내용이 같습니다(다른 곳에서 받은 같은 리포트): "
                                          f"{same['source_firm']} {same['report_date']} {same['title']}"))
                continue
            seen[h] = pdf.name
            log(f"정보 추출: {pdf.name}")
            e = extract(pdf, use_llm=use_llm)
            rows.append(_row_from_extract(pdf.name, e, urls[i] if urls else ""))
            results.append((pdf.name, "추출" + (f" — 확인 필요: {e.check_labels()}" if e.check else "")))
    _write_manifest(manifest, rows)
    return results


def register_inbox(inbox: Path | None = None, scan: bool = True, urls: list[str] | None = None,
                   use_llm: bool | None = None, log=lambda m: None) -> list[tuple[str, str]]:
    """data/inbox의 PDF를 등록한다. 등록한 PDF는 inbox/done/으로 옮긴다. 반환: [(파일 이름, 결과 메시지)]
    1) scan=True면 manifest에 없는 PDF의 정보를 자동 추출해 manifest에 추가한다(scan_inbox).
    2) manifest의 줄 중 check 칸이 빈 줄을 등록한다. check에 적힌 칸은 사람이 확인한 뒤 check를 지우면 다음에 등록된다."""
    inbox = Path(inbox or config.INBOX_DIR)
    results = scan_inbox(inbox, urls, use_llm, log) if scan else []
    manifest = inbox / "manifest.csv"
    rows = _read_manifest(manifest)
    if not rows:
        return results
    remaining = []
    for row in rows:
        pdf = inbox / (row.get("file") or "")
        if not pdf.is_file():
            results.append((row.get("file", ""), "파일 없음(다음에 다시 시도)"))
            remaining.append(row)
            continue
        if (row.get("check") or "").strip():
            results.append((pdf.name, f"확인 필요: {row['check']} — manifest.csv에서 확인·수정한 뒤 check 칸을 비우세요"))
            remaining.append(row)
            continue
        try:
            r = register_pdf(pdf, row.get("source_firm", ""), row.get("sector", ""), row.get("report_date", ""),
                             row.get("title", ""), row.get("source_url"))
        except RegistrationError as e:
            results.append((pdf.name, f"등록 실패: {e}"))
            remaining.append(row)
            continue
        done = inbox / "done"
        done.mkdir(exist_ok=True)
        shutil.move(str(pdf), done / pdf.name)
        results.append((pdf.name, "등록" if r.created else f"이미 등록됨({r.report_id})"))
    _write_manifest(manifest, remaining)
    return results


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="리포트 PDF 등록")
    ap.add_argument("pdf", nargs="?", type=Path)
    ap.add_argument("--inbox", action="store_true", help="data/inbox의 PDF 정보를 추출하고 확인된 줄을 등록")
    ap.add_argument("--urls", type=Path, help="원문 주소 목록 파일(한 줄에 하나, PDF를 받은 순서대로)")
    ap.add_argument("--no-llm", action="store_true", help="표지 읽기(Claude Haiku)를 하지 않음(기본은 필요할 때만)")
    ap.add_argument("--firm")
    ap.add_argument("--sector")
    ap.add_argument("--date")
    ap.add_argument("--title")
    ap.add_argument("--url")
    a = ap.parse_args()
    if a.inbox:
        urls = None
        if a.urls:
            urls = [l.strip() for l in a.urls.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
        for name, msg in register_inbox(urls=urls, use_llm=False if a.no_llm else None, log=print):
            print(f"{name}: {msg}" if name else msg)
        return
    if not a.pdf:
        ap.error("PDF 경로 또는 --inbox가 필요합니다")
    try:
        r = register_pdf(a.pdf, a.firm or "", a.sector or "", a.date or "", a.title or "", a.url)
    except RegistrationError as e:
        sys.exit(f"등록 실패: {e}")
    print(("등록: " if r.created else "이미 등록됨: ") + r.report_id)


if __name__ == "__main__":
    main()

"""파싱 단계: 등록된 PDF → Docling 문서(JSON). Docling 전용 가상환경에서 별도 프로세스로 실행한다.

Docling은 torch를 쓴다. Windows에서 torch와 onnxruntime(검색 모델)을 한 프로세스에 올리면 OpenMP 충돌이 날 수 있어
앱·처리 파이프라인과 분리했다. 쪽당 수 초가 걸리므로 화면에서는 백그라운드로 처리한다.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from .. import config

WORKER = Path(__file__).with_name("docling_worker.py")


class ParseError(RuntimeError):
    pass


def parsed_path(report_id: str) -> Path:
    return config.PARSED_DIR / f"{report_id}.docling.json"


def parse(report: dict) -> dict:
    """반환: {'pages': int, 'seconds': float}. 이미 파싱한 결과가 있으면 다시 하지 않는다."""
    out = parsed_path(report["id"])
    if out.exists():
        doc = json.loads(out.read_text(encoding="utf-8"))
        return {"pages": len(doc.get("pages", {})), "seconds": 0.0, "cached": True}
    if not config.DOCLING_PYTHON.exists():
        raise ParseError(f"Docling 가상환경이 없습니다: {config.DOCLING_PYTHON} (README '설치' 참고)")
    # 먼저 내려받아 둔 모델로만(오프라인) 실행한다. Docling은 실행할 때마다 Hugging Face 서버에 모델 갱신을 확인하는데,
    # 그 연결이 끊기면 모델이 있어도 실패한다. 모델이 아직 없을 때(처음 실행)만 온라인으로 다시 시도한다.
    for offline in (True, False):
        env = {**os.environ, **({"HF_HUB_OFFLINE": "1"} if offline else {})}
        proc = subprocess.run([str(config.DOCLING_PYTHON), str(WORKER), report["pdf_path"], str(out)],
                              capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=config.DOCLING_TIMEOUT, env=env)
        if proc.returncode == 0 and out.exists():
            break
    if proc.returncode != 0 or not out.exists():
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
        raise ParseError("Docling 실패: " + " / ".join(tail))
    last = [l for l in proc.stdout.strip().splitlines() if l.startswith("{")]
    return json.loads(last[-1]) if last else {"pages": None, "seconds": None}


def load(report_id: str) -> dict:
    return json.loads(parsed_path(report_id).read_text(encoding="utf-8"))

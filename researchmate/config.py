"""경로·모델·서비스 범위 설정. 값은 환경 변수(.env)로 바꿀 수 있다."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _path(env: str, default: Path) -> Path:
    v = os.getenv(env)
    return Path(v) if v else default


# ── 저장 위치 ───────────────────────────────────────────────────────────────
DATA_DIR = _path("RM_DATA_DIR", ROOT / "data")
INBOX_DIR = DATA_DIR / "inbox"            # 내려받은 PDF + manifest.csv를 두면 자동 등록
REPORTS_DIR = DATA_DIR / "reports"        # 등록된 원문 PDF (재배포하지 않음, gitignore)
PARSED_DIR = DATA_DIR / "parsed"          # Docling 파싱 결과
CLEAN_DIR = DATA_DIR / "clean"            # 정제된 블록
CHUNKS_DIR = DATA_DIR / "chunks"          # 검색 단위로 나눈 청크
INDEX_DIR = DATA_DIR / "index"            # ChromaDB + 키워드 검색 단어
DB_PATH = DATA_DIR / "researchmate.db"    # 리포트 메타데이터·처리 상태·처리 로그

# ── 모델 ────────────────────────────────────────────────────────────────────
MODELS_DIR = _path("RM_MODELS_DIR", ROOT / "models")
KURE_DIR = _path("RM_KURE_DIR", MODELS_DIR / "kure-onnx")
RERANK_DIR = _path("RM_RERANK_DIR", MODELS_DIR / "bge-reranker-ko-onnx-int8")
LLM_FAST = os.getenv("RM_LLM_FAST", "claude-haiku-5-5")     # 질문 분석
LLM_STRONG = os.getenv("RM_LLM_STRONG", "claude-sonnet-5-5")    # 답변·보고서 작성, Agent
# 1이면 리포트가 색인될 때마다 관심 주제와 맞는지 보고 Agent 브리핑을 만든다(유료). 기본은 꺼짐
AUTO_BRIEFING = os.getenv("RM_AUTO_BRIEFING", "0") == "1"
# 리포트 등록 시 표지 읽기(Claude Haiku): auto=글자 규칙이 못 찾았거나 의심스러울 때만 / always / never
COVER_LLM = os.getenv("RM_COVER_LLM", "auto").strip().lower()

# Docling은 torch를 쓰므로 별도 가상환경에서 실행한다(onnxruntime과 같은 프로세스에 올리지 않음).
DOCLING_PYTHON = _path("RM_DOCLING_PYTHON", ROOT / ".venv-docling" / "Scripts" / "python.exe")
DOCLING_TIMEOUT = int(os.getenv("RM_DOCLING_TIMEOUT", "1800"))

# ── 서비스 범위 ─────────────────────────────────────────────────────────────
SECTORS = ("반도체", "자동차")
SECTOR_ALIASES = {
    "반도체": "반도체", "메모리": "반도체", "HBM": "반도체", "DRAM": "반도체", "디램": "반도체",
    "NAND": "반도체", "낸드": "반도체", "파운드리": "반도체", "비메모리": "반도체", "반도체장비": "반도체",
    "자동차": "자동차", "완성차": "자동차", "자동차부품": "자동차", "車": "자동차", "전기차": "자동차",
    "EV": "자동차", "하이브리드차": "자동차", "타이어": "자동차",
}


def normalize_sector(value: str | None) -> str | None:
    """질문·입력의 산업 표현 → 서비스 산업(반도체/자동차). 범위 밖이면 None."""
    if not value:
        return None
    v = value.strip()
    if v in SECTOR_ALIASES:
        return SECTOR_ALIASES[v]
    for alias, sector in SECTOR_ALIASES.items():
        if alias.lower() in v.lower():
            return sector
    return None

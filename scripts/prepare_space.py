"""Hugging Face Space에 올릴 두 폴더를 만든다.

    uv run python scripts/prepare_space.py <출력 폴더>

<출력 폴더>/space : 앱 코드 + Dockerfile + Space README → 공개 Space 저장소로 올린다
<출력 폴더>/data  : 색인(data/index), 청크(data/chunks), DB(data/researchmate.db), 검색 모델(models/kure-onnx)
                   → 비공개 dataset 저장소로 올린다. 원문 PDF(data/reports)와 파싱 중간 결과는 넣지 않는다.
"""
from __future__ import annotations

import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from researchmate import config  # noqa: E402

IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")


def build_space(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for d in ("app", "researchmate"):
        shutil.copytree(ROOT / d, out / d, ignore=IGNORE)
    for f in (ROOT / "deploy" / "space").iterdir():
        shutil.copy2(f, out / f.name)


def build_data(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    shutil.copytree(config.INDEX_DIR, out / "data" / "index", ignore=IGNORE)
    shutil.copytree(config.CHUNKS_DIR, out / "data" / "chunks", ignore=IGNORE)
    # 실행 중인 앱이 있어도 일관된 사본이 되도록 SQLite 백업 API로 복사한다
    src = sqlite3.connect(config.DB_PATH)
    dst = sqlite3.connect(out / "data" / "researchmate.db")
    with dst:
        src.backup(dst)
    src.close()
    dst.close()
    shutil.copytree(config.KURE_DIR, out / "models" / "kure-onnx", ignore=IGNORE)


def size(p: Path) -> str:
    n = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return f"{n / 1e6:,.0f} MB"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    base = Path(sys.argv[1]).resolve()
    if base == ROOT or ROOT in base.parents:
        sys.exit("출력 폴더는 저장소 밖에 두세요(데이터가 git에 섞이지 않도록).")
    build_space(base / "space")
    build_data(base / "data")
    print(f"space: {base / 'space'} ({size(base / 'space')})")
    print(f"data : {base / 'data'} ({size(base / 'data')}), 원문 PDF 없음")

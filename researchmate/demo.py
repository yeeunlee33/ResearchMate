"""데모 모드: 평가자 한 명에게 웹으로 공개할 때 쓰는 접속 코드와 사용 한도.

RM_DEMO=1이면 켜진다. 질문·Agent 실행 횟수와 누적 비용을 한도 안으로 막고,
리포트 등록·관심 주제 수정처럼 데이터를 바꾸는 기능은 숨긴다.

사용량은 state 파일(JSON)에 남긴다. Hugging Face Space처럼 재시작하면 디스크가 비워지는 곳에서는
RM_DATA_REPO(비공개 데이터 저장소)에 같은 파일을 올려 두고 시작할 때 다시 읽는다.
"""
from __future__ import annotations

import hmac
import json
import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from . import config, db

ENABLED = os.getenv("RM_DEMO", "0") == "1"
ACCESS_CODE = os.getenv("RM_ACCESS_CODE", "")
MAX_QUESTIONS = int(os.getenv("RM_DEMO_MAX_QUESTIONS", "5"))
MAX_BRIEFINGS = int(os.getenv("RM_DEMO_MAX_BRIEFINGS", "1"))
BUDGET_USD = float(os.getenv("RM_DEMO_BUDGET_USD", "2.0"))
DATA_REPO = os.getenv("RM_DATA_REPO", "")        # 예: 사용자명/researchmate-data (비공개 dataset)
HF_TOKEN = os.getenv("HF_TOKEN", "")
STATE_NAME = "demo_state.json"

_lock = threading.Lock()


@dataclass
class State:
    questions: int = 0
    briefings: int = 0
    cost_usd: float = 0.0


def state_path() -> Path:
    return config.DATA_DIR / STATE_NAME


def check_code(entered: str, expected: str | None = None) -> bool:
    expected = ACCESS_CODE if expected is None else expected
    return bool(expected) and hmac.compare_digest(entered.strip().encode(), expected.encode())


def load() -> State:
    p = state_path()
    if not p.exists():
        return State()
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return State(int(d.get("questions", 0)), int(d.get("briefings", 0)), float(d.get("cost_usd", 0.0)))
    except (ValueError, OSError):
        return State()


def save(s: State) -> None:
    p = state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(s), ensure_ascii=False), encoding="utf-8")
    _push(p)


def _push(p: Path) -> None:
    """비공개 데이터 저장소에 사용량을 올린다(재시작 후에도 한도가 유지되도록). 실패해도 앱은 계속 쓴다."""
    if not (DATA_REPO and HF_TOKEN):
        return
    try:
        from huggingface_hub import HfApi
        HfApi(token=HF_TOKEN).upload_file(path_or_fileobj=str(p), path_in_repo=f"data/{STATE_NAME}", repo_id=DATA_REPO,
                                          repo_type="dataset", commit_message="demo usage")
    except Exception:   # noqa: BLE001
        pass


def remaining(kind: str, s: State | None = None) -> int:
    """남은 횟수. 비용 한도를 넘었으면 0."""
    s = s or load()
    if s.cost_usd >= BUDGET_USD:
        return 0
    if kind == "question":
        return max(0, MAX_QUESTIONS - s.questions)
    if kind == "briefing":
        return max(0, MAX_BRIEFINGS - s.briefings)
    raise ValueError(kind)


def cost_since(ts: str) -> float:
    """ts(db.now() 형식) 이후 기록된 LLM 비용 합계."""
    with db.connect() as con:
        return float(con.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM llm_calls WHERE created_at >= ?",
                                 (ts,)).fetchone()[0])


def try_start(kind: str) -> tuple[bool, str]:
    """한도 안이면 횟수를 먼저 1 늘리고 시작 시각을 돌려준다(동시에 눌러도 한도를 넘지 않게)."""
    with _lock:
        s = load()
        if remaining(kind, s) <= 0:
            return False, ""
        if kind == "question":
            s.questions += 1
        else:
            s.briefings += 1
        save(s)
    return True, db.now()


def finish(started_at: str) -> None:
    """작업이 끝나면 그동안 쓴 비용을 더한다."""
    with _lock:
        s = load()
        s.cost_usd = round(s.cost_usd + cost_since(started_at), 6)
        save(s)


def fetch_data() -> None:
    """비공개 데이터 저장소(data/…, models/kure-onnx/…)를 프로젝트 폴더에 내려받는다(이미 있으면 건너뜀).
    원문 PDF는 저장소에 없다. 앱은 원문 링크로만 안내한다."""
    if not (DATA_REPO and HF_TOKEN):
        return
    if (config.DATA_DIR / "researchmate.db").exists() and config.KURE_DIR.exists():
        return
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=DATA_REPO, repo_type="dataset", token=HF_TOKEN, local_dir=str(config.ROOT))

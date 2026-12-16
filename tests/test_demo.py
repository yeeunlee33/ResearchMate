"""평가용 데모 모드: 접속 코드, 횟수·비용 한도, 사용량 유지."""
import pytest

from researchmate import db, demo, usage


@pytest.fixture(autouse=True)
def limits(monkeypatch):
    monkeypatch.setattr(demo, "MAX_QUESTIONS", 2)
    monkeypatch.setattr(demo, "MAX_BRIEFINGS", 1)
    monkeypatch.setattr(demo, "BUDGET_USD", 1.0)
    monkeypatch.setattr(demo, "DATA_REPO", "")      # 테스트에서는 외부 저장소에 올리지 않는다


def test_access_code():
    assert demo.check_code(" abc123 ", "abc123")
    assert not demo.check_code("abc12", "abc123")
    assert not demo.check_code("", "")              # 코드를 정하지 않으면 아무도 못 들어온다


def test_question_limit_and_persisted_count():
    assert demo.remaining("question") == 2
    assert demo.try_start("question")[0]
    assert demo.try_start("question")[0]
    assert demo.try_start("question") == (False, "")
    assert demo.load().questions == 2               # 파일에 남아 재시작 후에도 유지된다
    assert demo.remaining("briefing") == 1


def test_budget_blocks_everything():
    with db.connect():
        pass
    ok, started = demo.try_start("question")
    assert ok
    with usage.run("qa", "q"):
        usage.record_call("strong", "claude-sonnet-5-5", input_tokens=500_000)   # $1.00
    demo.finish(started)
    s = demo.load()
    assert s.cost_usd == pytest.approx(1.0)
    assert demo.remaining("question", s) == 0 and demo.remaining("briefing", s) == 0


def test_broken_state_file_starts_fresh():
    demo.state_path().parent.mkdir(parents=True, exist_ok=True)
    demo.state_path().write_text("{not json", encoding="utf-8")
    assert demo.load() == demo.State()

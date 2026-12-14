from researchmate.ingest.chunk import chunk_report, split_table
from researchmate.ingest.clean import axis_ticks, is_boiler_sentence, remove_boilerplate, sentence_keys

LEGAL = "당사는 자료 작성일 현재 본 조사분석자료에 언급된 종목의 지분을 1% 이상 보유하고 있지 않습니다."


def test_axis_ticks_keep_values():
    items = [(0, "1,000"), (1, "1,200"), (2, "1,400"), (3, "68.4"), (4, "17 18 19 20")]
    assert axis_ticks(items) == {0, 1, 2, 4}


def test_boilerplate_needs_repetition_or_strong_words():
    weak = "본 자료는 투자 판단의 참고 자료로 작성되었으며 투자에 대한 최종 책임은 투자자 본인에게 있습니다"
    keys = sentence_keys([{"type": "text", "text": weak}])
    assert not is_boiler_sentence(weak, {})                              # 반복 없으면 남긴다
    assert is_boiler_sentence(weak, {k: 3 for k in keys})                 # 3개 리포트 반복 + 법적 단어
    assert is_boiler_sentence(LEGAL, {})                                  # 강한 고지 단어는 반복 없이도
    assert not is_boiler_sentence("투자의견 매수, 목표주가 85,000원으로 상향", {})


def test_remove_boilerplate_keeps_tables_and_content():
    blocks = [{"type": "text", "page": 1, "text": "HBM 수요가 늘어 실적이 개선될 전망이다."},
              {"type": "text", "page": 9, "text": LEGAL},
              {"type": "table", "page": 2, "text": LEGAL},
              {"type": "text", "page": 9, "text": "Analyst 홍길동 02-123-4567"}]
    keep, removed = remove_boilerplate(blocks, {})
    assert [b["page"] for b in keep] == [1, 2]
    assert {r["reason"] for r in removed} == {"legal_boilerplate", "analyst_contact"}


def _report(blocks):
    return {"id": "abc", "source_firm": "하나증권", "sector": "반도체", "report_date": "2026-11-20",
            "title": "반도체 점검", "source_url": "https://x", "filename": "f.pdf", "blocks": blocks}


def test_chunk_structure_and_header():
    blocks = [{"type": "heading", "page": 1, "section": "업황", "text": "업황"},
              {"type": "text", "page": 1, "section": "업황", "text": "메모리 가격이 오른다. " * 10},
              {"type": "table", "page": 2, "section": "업황", "caption": "실적 추정", "text": "| a | b |\n|---|---|\n| 1 | 2 |"}]
    cs = chunk_report(_report(blocks))
    assert len(cs) == 2
    assert cs[0]["text"].startswith("[하나증권 | 2026-11-20 | 반도체 점검 | 섹션: 업황]")
    assert cs[1]["page_start"] == 2 and "표/그림: 실적 추정" in cs[1]["text"]
    assert cs[0]["chunk_id"] == "abc:0" and cs[1]["total_chunks"] == 2 and cs[0]["source_url"] == "https://x"


def test_split_large_table_repeats_header():
    rows = "\n".join(f"| 행{i} | {i * 1.5:.1f} |" for i in range(200))
    pieces = split_table({"caption": "표", "text": "| 항목 | 값 |\n|---|---|\n" + rows}, 400)
    assert len(pieces) > 1
    assert all("| 항목 | 값 |" in p for p in pieces)
    assert pieces[0].startswith("표 (1/")

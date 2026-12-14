# ResearchMate

증권사 산업 리포트를 근거로 질문에 답하는 AI 리서치 서비스입니다. 분석 범위는 **반도체·자동차** 두 업종입니다.

| 구분 | 기능 |
|---|---|
| 필수 | 리포트 등록 후 자동 처리(파싱 → 정제 → 청킹 → 색인), 질문 유형 분석, 하이브리드 검색, 출처(리포트·페이지·원문 링크)가 붙은 답변과 보고서 |
| 선택 | Agent 기반 모니터링: 관심 주제와 맞는 새 리포트를 과거 자료·다른 증권사 자료와 비교해 의미 있는 변화가 있을 때만 브리핑('Agent 브리핑' 화면) |

## 결과물 링크

- 시연 영상: (추가 예정)
- 최종 보고서: (추가 예정)
- 서비스 체험: (배포한 경우 추가)

## 화면

| 질문 · 분석 | Agent 브리핑 |
|---|---|
| ![질문 · 분석](docs/screenshots/qa.png) | ![Agent 브리핑](docs/screenshots/briefing.png) |
| **대시보드** | **리포트 목록 · 등록** |
| ![대시보드](docs/screenshots/dashboard.png) | ![리포트 등록](docs/screenshots/reports.png) |

## 데이터와 결과

**수집한 리포트** (2026-12-14 기준): 47건, 증권사 12곳

| 업종 | 리포트 | 증권사 | 발간 기간 |
|---|---|---|---|
| 반도체 | 25건 | 11곳 | 2026-08-10 ~ 2026-12-08 |
| 자동차 | 22건 | 10곳 | 2025-11-10 ~ 2026-12-14 |

리포트 원문은 저장소에 포함하지 않습니다(아래 데이터 수집 정책). 리포트별 증권사·발간일·제목·원문 링크는 앱의 '리포트 목록' 화면에서 볼 수 있습니다.

**검색 평가** (`eval/questions.jsonl` 40문항 중 답이 있는 36문항, 반도체 리포트 25건 대상, LLM 호출 없음)

| 지표 | 결과 | 뜻 |
|---|---|---|
| hit@1 | 0.917 | 정답 리포트가 검색 1위인 비율 |
| hit@3 / hit@5 | 1.0 / 1.0 | 정답 리포트가 상위 3개·5개 안에 드는 비율 |
| MRR | 0.954 | 정답 리포트 순위의 역수 평균 |
| page_hit@5 | 1.0 | 정답 쪽이 상위 5개 근거 안에 드는 비율 |

1위를 놓친 3문항은 같은 증권사의 비슷한 주간 리포트(2건)와, 정답이 3위였던 경우(1건)입니다. 답변 평가(출처 포함률, 답할 수 없는 질문의 판단 보류 등)는 아래 '평가'의 `--answer` 실행 결과로 보완합니다.

## 구조

```
researchmate/
  config.py, firms.py, db.py     설정, 증권사 이름 정규화, SQLite(처리 상태·이벤트 로그)
  ingest/                        register → parse(Docling) → clean → chunk → index, pipeline(자동 처리)
  retrieval/                     KURE-v1 임베딩(ONNX), Kiwi+BM25, ChromaDB, 하이브리드 검색, 재정렬(선택)
  analysis/                      질문 분석(7개 유형), 근거 선택, 답변·보고서 작성
  agent/                         Agent 도구 6개(tools.py), 브리핑 생성(briefing.py)
  evaluation.py                  평가(검색 정확도, 답변 출처·판단 보류·비용)
eval/questions.jsonl             평가 질문
app/streamlit_app.py             대시보드 / 질문·분석 / Agent 브리핑 / 리포트 목록·등록 / 관심 주제 설정
scripts/export_onnx.py           검색 모델 ONNX 변환
tests/                           pytest
```

## 설치

Python 3.11–3.12와 [uv](https://docs.astral.sh/uv/)가 필요합니다.

```powershell
uv sync
```

**Docling 환경**은 앱 환경과 분리합니다. Windows에서 torch와 onnxruntime의 OpenMP가 충돌하기 때문이며, 파싱은 하위 프로세스로 실행됩니다.

```powershell
uv venv .venv-docling --python 3.12
uv pip install --python .venv-docling docling
```

**검색 모델**은 torch가 있는 별도 환경에서 한 번만 변환합니다. 자세한 방법은 `scripts/export_onnx.py`의 설명에 있습니다. 변환 결과는 `models/`에 저장됩니다(검색 모델 약 2.2GB, 선택인 재정렬 모델 약 1.3GB). 크기 때문에 저장소에는 넣지 않습니다. 다른 위치에 있는 모델을 쓰려면 `.env`에서 경로를 지정합니다.

**설정**은 `.env.example`을 `.env`로 복사하고 `ANTHROPIC_API_KEY`를 채웁니다.

## 데이터 수집 정책

- 리포트는 **사용자가 직접 내려받아 등록**합니다. 네이버 금융, 한경 컨센서스 등 주요 리포트 제공 사이트는 robots.txt로 자동 수집을 금지하므로 크롤러를 두지 않습니다.
- 등록할 때 원문 URL을 함께 받고, 답변에서는 원문 링크와 페이지만 안내합니다. PDF 자체는 재배포하지 않습니다.
- `data/`와 `models/`는 git에 포함하지 않습니다.
- 답변은 리포트 내용의 요약·비교이며 투자 권유가 아닙니다. 매수·매도 추천 요청은 거절합니다.

## 리포트 등록

**리포트 정보 자동 추출**(`researchmate/ingest/extract.py`): 먼저 PDF 글자에서 증권사(애널리스트 이메일 도메인, 증권사 이름), 발간일(첫 쪽 날짜), 산업(관련어 빈도), 제목(첫 쪽 위쪽에서 가장 큰 글씨 줄, 업종명·투자의견 같은 꼬리표 줄 제외)을 찾습니다(무료).

글자 규칙이 어떤 칸을 못 찾았거나, 찾은 발간일이 PDF 생성일과 7일 넘게 달라 본문 속 다른 날짜를 집은 것으로 의심될 때만 첫 쪽을 이미지로 만들어 Claude Haiku로 표지를 읽습니다(건당 약 $0.0005). 표지가 그림인 리포트도 이렇게 채웁니다. 47건 기준으로 15건에서만 표지를 읽었고, 글자 규칙이 틀린 발간일 2건을 모두 이 단계에서 잡았습니다. `.env`의 `RM_COVER_LLM`으로 `auto`(기본) / `always` / `never`를 고릅니다.

두 결과가 다르거나 문서에 없어 추정한 칸(예: 발간일이 없는 리포트는 PDF 생성일)은 '확인 필요'로 표시합니다. 원문 주소는 PDF에 없으므로 직접 넣습니다. 앱 등록 화면에서는 PDF를 올리면 이 값으로 입력칸이 채워지고, 표지를 읽었다면 그 이유가 함께 표시됩니다.

다음 세 방법 모두 등록 즉시 같은 검증을 거칩니다.

- 업종은 반도체·자동차만 받습니다.
- 날짜는 YYYY-MM-DD 형식이어야 하고 미래 날짜는 받지 않습니다.
- 증권사·제목은 필수이고 URL은 http(s)여야 합니다.
- PDF가 아니면 거절합니다.
- 내용이 같은 PDF는 중복으로 처리합니다.

1. **앱**: 리포트 목록·등록 페이지에서 PDF를 올리면 처리가 자동으로 시작됩니다.
2. **받은 편지함**: PDF를 `data/inbox/`에 넣고 실행합니다. 원문 주소 목록(`urls.txt`, 한 줄에 하나, PDF를 받은 순서대로)은 선택입니다.
   ```powershell
   uv run python -m researchmate.ingest.register --inbox --urls urls.txt
   ```
   `manifest.csv`에 없는 PDF는 증권사·산업·발간일·제목을 자동으로 읽어 `manifest.csv`에 줄을 추가합니다. 확인할 칸이 없으면 바로 등록하고, 있으면 `check` 열에 적어 둡니다. 그 칸을 고치고 `check`를 비운 뒤 다시 실행하면 등록됩니다. 내용이 같은 PDF(중복 다운로드)는 건너뜁니다. 등록에 성공한 PDF는 `inbox/done/`으로 옮겨집니다.
3. **CLI**
   ```powershell
   uv run python -m researchmate.ingest.register report.pdf --firm 하나증권 --sector 반도체 --date 2026-11-20 --title "반도체 업황 점검" --url https://...
   ```

## 자동 처리

처리 상태는 `registered → parsed → cleaned → chunked → indexed` 순서로 진행되며, 실패하면 `failed`, 중복이면 `duplicate`가 됩니다. 실패한 리포트는 실패한 단계부터 다시 처리합니다. 처리는 한 번에 하나의 프로세스만 실행됩니다(잠금 파일 사용).

```powershell
uv run python -m researchmate.ingest.pipeline                 # 대기 중인 리포트 모두 처리
```

```powershell
uv run python -m researchmate.ingest.pipeline --watch         # 받은 편지함 등록과 처리를 주기적으로 반복
```

```powershell
uv run python -m researchmate.ingest.pipeline --reclean       # 리포트가 늘어난 뒤 반복 고지문 기준으로 다시 정제
```

반복 고지문 제거는 여러 리포트에 반복해 나오는 문장을 기준으로 합니다. 따라서 리포트가 적을 때는 일부 고지문이 남을 수 있습니다. 리포트가 쌓이면 `--reclean`을 실행하세요.

## 실행

```powershell
uv run streamlit run app/streamlit_app.py
```

질문 분석에는 Claude Haiku 5.5를, 답변·보고서 작성에는 Claude Opus 5.5를 씁니다. 일반 질문은 호출 2회, 종합 보고서는 증권사 수에 따라 4회 이상입니다. 모델은 `.env`의 `RM_LLM_FAST`, `RM_LLM_STRONG`으로 바꿀 수 있습니다.

**관심 주제 설정** 화면에서 HBM, 관세처럼 관심 있는 기업·제품·이슈 키워드를 등록하면, 대시보드의 "관심 주제 리포트"에 키워드가 제목·본문에 나온 리포트가 맞는 이유와 함께 표시됩니다. 관심 증권사를 고르면 그 증권사의 리포트도 함께 모읍니다. 산업이 2개뿐이라 산업은 범위를 좁히는 선택 조건입니다. 등록 후 7일 이내 리포트에는 🆕 표시가 붙습니다. 브리핑 수신 여부도 함께 저장되며, Agent 브리핑 기능에서 사용합니다.

LLM 호출마다 모델, 입력·출력 토큰, 추정 비용, 처리 시간이 SQLite(`runs`, `llm_calls` 테이블)에 기록됩니다. 답변 아래에 질문 1건의 사용량이, 대시보드에 오늘·누적 비용과 질문당 평균 비용·시간이 표시됩니다. 비용은 `researchmate/usage.py`의 가격표 기준 추정치입니다. 재정렬 모델은 앱에서 켜고 끌 수 있으며, 켜면 정확도가 오르는 대신 답변이 10초 정도 늦어집니다.

## Agent 브리핑

관심 주제와 맞는 새 리포트가 색인되면 Agent가 도구를 써서 과거 브리핑, 같은 증권사의 이전 리포트, 다른 증권사 리포트를 찾아 비교합니다. 결과는 세 가지 중 하나로 저장됩니다.

- **briefed**: 의미 있는 변화가 있어 브리핑을 등록합니다. 관련성, 달라진 점, 근거(리포트·쪽·인용), 확인되지 않은 부분, 후속 질문이 들어갑니다.
- **no_change**: 관련은 있지만 새로 알릴 내용이 없습니다.
- **held**: 근거가 부족해 판단을 보류합니다.

**화면**: 앱의 'Agent 브리핑' 화면에서 관심 설정과 맞는 미확인 리포트와 예상 비용을 보고 실행합니다(발간일 오래된 순, 건수 선택). 브리핑 카드에는 관련성, 달라진 점, 근거(증권사·발간일·쪽·인용·원문 링크), 확인되지 않은 부분, 후속 질문 버튼(누르면 '질문 · 분석' 화면에 질문이 채워짐), Agent 실행 기록(도구 호출 순서·시간·비용)이 표시됩니다. 읽지 않은 브리핑 수는 사이드바와 대시보드에 나옵니다. 새 내용 없음·보류·오류는 별도 탭에 이유와 함께 모입니다.

관심 주제와 관련 없는 리포트에는 Agent를 실행하지 않습니다(비용 없음). 근거는 Agent가 도구로 실제 확인한 리포트·쪽만 받고, 현재 리포트 발간일 이후 자료는 보지 못합니다. 조회 도구 8회, 모델 호출 12회, 4분으로 제한하며, 도구 호출은 `agent_steps`, 비용은 `runs`(kind=briefing)에 기록됩니다. 사용자·리포트당 브리핑은 1건이라 다시 처리해도 반복 생성되지 않습니다.

```powershell
uv run python -m researchmate.agent.briefing          # 대상 리포트와 예상 비용만 출력
```

```powershell
uv run python -m researchmate.agent.briefing --yes    # 실행(유료, 건당 약 $0.1~0.2)
```

`.env`에 `RM_AUTO_BRIEFING=1`을 넣으면 자동 처리 중 색인이 끝난 리포트마다 브리핑을 만듭니다. 리포트를 한꺼번에 많이 등록할 때는 비용이 쌓이므로 기본값은 꺼져 있습니다.

## 평가

`eval/questions.jsonl`에 질문과 정답 근거 리포트(증권사·발간일·쪽)를 적고 실행합니다. 형식은 `researchmate/evaluation.py` 맨 위 설명에 있습니다.

```powershell
uv run python -m researchmate.evaluation eval/questions.jsonl
```

기본 실행은 LLM을 호출하지 않는 검색 평가입니다. 정답 리포트가 상위 1·3·5개 리포트 안에 드는 비율(hit@k), MRR, 정답 쪽 적중률을 잽니다. `--answer`를 붙이면 예상 비용만 보여 주고, `--answer --yes`로 실제 답변 평가를 실행합니다. 답변 평가는 출처 포함률, 답할 수 없는 질문에서의 판단 보류 정확도, 질문 유형 정확도, 질문당 비용·시간을 잽니다. 결과는 `data/eval/<시각>/`에 CSV와 `summary.json`으로 저장됩니다. 답변이 원문과 맞는지는 `answer.csv`를 보고 사람이 확인합니다.

## 테스트

```powershell
uv run pytest
```

테스트는 임시 데이터 폴더와 가짜 임베딩을 써서 모델·API 키 없이 실행됩니다.

## 사용한 오픈소스와 모델

| 이름 | 용도 |
|---|---|
| [KURE-v1](https://huggingface.co/nlpai-lab/KURE-v1) (고려대 NLP&AI 연구실) | 한국어 검색 임베딩 |
| [bge-reranker-v2-m3-ko](https://huggingface.co/dragonkue/bge-reranker-v2-m3-ko) | 검색 결과 재정렬(선택) |
| [Docling](https://github.com/docling-project/docling) | PDF 구조 파싱(표·제목) |
| [PyMuPDF](https://github.com/pymupdf/PyMuPDF) | PDF 글자·표지 이미지 추출 |
| [Kiwi](https://github.com/bab2min/kiwipiepy), [rank-bm25](https://github.com/dorianbrown/rank_bm25) | 한국어 형태소 분석, 키워드 검색 |
| [ChromaDB](https://github.com/chroma-core/chroma) | 벡터 검색 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | torch 없이 모델 실행 |
| [LangChain Core](https://github.com/langchain-ai/langchain) | 프롬프트·문서 객체 |
| [Streamlit](https://github.com/streamlit/streamlit) | 웹 화면 |
| [Claude API](https://docs.anthropic.com/) (Anthropic) | 질문 분석, 답변·보고서 작성, 표지 읽기, Agent 브리핑 |

각 프로젝트의 라이선스를 따릅니다.

## 개발 과정 참고

- 검색 구성(KURE-v1 ONNX 변환, 하이브리드 검색, 재정렬)은 이전 개인 프로젝트에서 실험한 결과를 바탕으로 이 서비스에 맞게 다시 작성했습니다.
- 개발에는 AI 코딩 도구(Claude Code)를 함께 사용했습니다. 설계 결정, 평가 질문의 정답 확인, 리포트 정보 검수는 직접 했습니다.

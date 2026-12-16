# 평가용 데모 배포 (Google Cloud Run + 비공개 Hugging Face 데이터 저장소)

평가자가 설치 없이 링크와 접속 코드만으로 써 볼 수 있게, 앱을 데모 모드로 Cloud Run에 올린다.

| 무엇 | 어디에 | 공개 |
|---|---|---|
| 앱 코드 + Dockerfile(`deploy/space/`) | Cloud Run(Cloud Build로 이미지 빌드) | 앱 화면만 공개, 접속 코드 필요 |
| 색인·청크·DB·KURE 모델 | Hugging Face dataset 저장소 | **비공개**. 컨테이너가 시작할 때 `HF_TOKEN`으로 내려받음 |
| Claude API 키·토큰·접속 코드 | Cloud Run 환경 변수 | 프로젝트 소유자만 봄 |
| 원문 PDF | 올리지 않음 | 앱은 원문 링크로만 안내 |

Cloud Run은 접속이 없으면 인스턴스를 0개로 내리므로 평소 비용이 거의 없다. 대신 첫 접속 때 데이터를 내려받고 모델을 읽느라 2~3분 걸린다. 파일 시스템이 메모리에 있으므로 메모리를 8GiB로 둔다.

데모 모드(`RM_DEMO=1`, `researchmate/demo.py`):

- 접속 코드(`RM_ACCESS_CODE`)를 넣어야 들어갈 수 있다.
- 질문 5회, Agent 실행 1회, 누적 비용 $2까지만 쓸 수 있다(`RM_DEMO_MAX_QUESTIONS`, `RM_DEMO_MAX_BRIEFINGS`, `RM_DEMO_BUDGET_USD`).
- 사용량은 비공개 저장소의 `data/demo_state.json`에 올려 두어, 인스턴스가 새로 떠도 한도가 유지된다.
- 리포트 등록, 재처리, 관심 주제 수정, 재정렬 모델은 숨긴다. 기존 답변 기록·브리핑·리포트 목록은 볼 수 있다.

## 1. 올릴 폴더 만들기

```powershell
uv run python scripts/prepare_space.py C:\Users\kelly\ResearchMate_space
```

`space/`(약 0.4MB, 앱 코드)와 `data/`(약 2.4GB, 원문 PDF 없음)가 생긴다.

## 2. 데이터를 비공개 저장소에 올리기

```powershell
hf auth login
hf repos create <HF_ID>/researchmate-data --type dataset --private
hf upload-large-folder <HF_ID>/researchmate-data C:\Users\kelly\ResearchMate_space\data --repo-type dataset
```

## 3. Cloud Run에 배포

결제 계정이 연결된 프로젝트에서 한 번만:

```powershell
gcloud auth login
gcloud config set project <PROJECT_ID>
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
gcloud projects add-iam-policy-binding <PROJECT_ID> --member="serviceAccount:<PROJECT_NUMBER>-compute@developer.gserviceaccount.com" --role="roles/cloudbuild.builds.builder"
```

마지막 줄은 새 프로젝트에서 빌드가 `IAM permission denied`로 멈출 때 필요하다(소스 빌드용 기본 서비스 계정 권한).

```powershell
gcloud run deploy researchmate --source C:\Users\kelly\ResearchMate_space\space --region asia-northeast3 --port 7860 --memory 8Gi --cpu 2 --min-instances 0 --max-instances 1 --concurrency 20 --timeout 3600 --session-affinity --allow-unauthenticated --set-env-vars "RM_DATA_REPO=<HF_ID>/researchmate-data"
```

그다음 콘솔의 Cloud Run → researchmate → 새 버전 수정 및 배포 → 변수 및 보안 비밀에서 환경 변수를 추가한다.

| 이름 | 값 |
|---|---|
| `ANTHROPIC_API_KEY` | 데모 전용으로 새로 만든 Claude API 키 |
| `HF_TOKEN` | 데이터 저장소 읽기·쓰기 권한의 Fine-grained 토큰 |
| `RM_ACCESS_CODE` | 평가자에게 알려 줄 접속 코드 |

코드를 고쳐 다시 배포할 때는 `--set-env-vars`를 빼고 `gcloud run deploy researchmate --source … --region asia-northeast3`만 실행한다(`--set-env-vars`는 기존 환경 변수를 모두 바꾼다).

## 관리

- 사용량을 처음으로 되돌리기: 데이터 저장소에서 `data/demo_state.json`을 지운 뒤 새 버전을 배포한다.
- 평가가 끝나면 서비스 삭제: `gcloud run services delete researchmate --region asia-northeast3`

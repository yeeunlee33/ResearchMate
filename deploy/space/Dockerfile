# ResearchMate 평가용 데모 컨테이너 (Google Cloud Run · Hugging Face Docker Space 공용)
# 리포트 색인·DB·검색 모델은 이미지에 넣지 않고, 시작할 때 비공개 데이터 저장소(RM_DATA_REPO)에서 내려받는다.
FROM python:3.12-slim

# 앱 폴더를 앱 사용자 소유로 만든다(시작할 때 data/·models/를 여기에 내려받음)
RUN useradd -m -u 1000 user && mkdir -p /home/user/app && chown -R user:user /home/user/app
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .

# 데모 모드: 접속 코드·사용 한도. 비밀 값(ANTHROPIC_API_KEY, HF_TOKEN, RM_ACCESS_CODE)은 Space Secrets에 넣는다.
ENV RM_DEMO=1 \
    RM_LLM_FAST=claude-haiku-5-5 \
    RM_LLM_STRONG=claude-sonnet-5-5 \
    RM_COVER_LLM=never \
    RM_AUTO_BRIEFING=0

EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]

/**
 * ResearchMate 사용자 조사 설문을 Google Forms로 만든다(docs/설문지.md와 같은 내용).
 *
 * 사용법
 *   1. https://script.google.com → 새 프로젝트
 *   2. 이 파일 내용을 전부 붙여넣고 저장(Ctrl+S)
 *   3. 위쪽 함수 선택에서 createSurvey → 실행 → 권한 허용
 *   4. 아래 '실행 로그'에 나온 편집 링크와 응답 링크를 확인한다. 폼은 내 Google Drive에 저장된다.
 *
 * 실행할 때마다 새 폼이 하나씩 만들어지므로 한 번만 실행한다.
 */
function createSurvey() {
  const form = FormApp.create('[5분 설문] 증권사 리포트 이용 경험 조사');
  form.setDescription(
    '안녕하세요. 증권사 리포트를 더 쉽게 찾고 비교하도록 돕는 AI 서비스를 기획하고 있는 대학생 프로젝트 팀입니다.\n' +
    '투자할 때 리포트나 정보를 찾으면서 겪는 불편을 여쭤보려 합니다. 약 5분 걸리며, 응답은 익명으로 수업 프로젝트 분석에만 쓰입니다.\n' +
    '정답은 없으니 평소 경험대로 편하게 답해 주세요. 감사합니다!');
  form.setCollectEmail(false);
  form.setProgressBar(true);
  form.setConfirmationMessage('참여해 주셔서 감사합니다! 응답은 수업 프로젝트 분석에만 사용됩니다.');

  // ── 섹션 1. 응답자 확인 ─────────────────────────────────────────────
  const q1 = form.addMultipleChoiceItem()
    .setTitle('1. 주식 투자 경험이 있으신가요?')
    .setRequired(true);

  form.addPageBreakItem().setTitle('응답자 정보');
  form.addMultipleChoiceItem()
    .setTitle('2. 투자(또는 금융 공부)를 한 기간은?')
    .setChoiceValues(['1년 미만', '1~3년', '3~5년', '5년 이상'])
    .setRequired(true);
  form.addMultipleChoiceItem()
    .setTitle('3. 연령대는?')
    .setChoiceValues(['10대', '20대', '30대', '40대', '50대 이상']);

  // ── 섹션 2. 지금 정보를 찾는 방법 ───────────────────────────────────
  form.addPageBreakItem().setTitle('지금 정보를 찾는 방법');
  form.addCheckboxItem()
    .setTitle('4. 투자 판단을 할 때 주로 참고하는 정보는? (모두 선택)')
    .setChoiceValues(['증권사 리포트', '뉴스 기사', '유튜브·방송',
      '온라인 커뮤니티(종목 토론방, 카페, 오픈채팅 등)', '증권사 앱의 종목 정보', 'ChatGPT 등 AI 서비스'])
    .showOtherOption(true)
    .setRequired(true);
  form.addMultipleChoiceItem()
    .setTitle('5. 증권사 리포트(기업·산업 분석)를 얼마나 자주 보시나요?')
    .setChoiceValues(['거의 매일', '주 1~2회', '월 1~2회', '거의 안 본다', '본 적 없다'])
    .setRequired(true);
  form.addCheckboxItem()
    .setTitle('6. 리포트를 주로 어디서 보시나요? (모두 선택)')
    .setHelpText('리포트를 본 적이 없으면 건너뛰어도 됩니다.')
    .setChoiceValues(['네이버 증권(리서치)', '한경 컨센서스', '증권사 앱·홈페이지', '커뮤니티·지인이 공유한 파일'])
    .showOtherOption(true);
  form.addMultipleChoiceItem()
    .setTitle('7. 관심 산업(예: 반도체)에 대해 여러 증권사 리포트를 찾아 비교하려면 보통 얼마나 걸리나요?')
    .setChoiceValues(['10분 미만', '10~30분', '30분~1시간', '1시간 이상', '비교해 본 적 없다'])
    .setRequired(true);

  // ── 섹션 3. 불편했던 점 ─────────────────────────────────────────────
  form.addPageBreakItem().setTitle('불편했던 점');
  form.addCheckboxItem()
    .setTitle('8. 리포트를 볼 때 어려운 점은? (최대 3개)')
    .setChoiceValues(['어떤 리포트를 봐야 할지 모르겠다', '분량이 많아 읽는 데 오래 걸린다',
      '증권사마다 의견이 어떻게 다른지 비교하기 어렵다', '이전 전망과 무엇이 달라졌는지 알기 어렵다',
      '전문 용어가 어렵다', '새 리포트가 나온 걸 뒤늦게 안다',
      '어떤 수치나 주장이 어느 리포트에서 나왔는지 다시 찾기 어렵다'])
    .showOtherOption(true)
    .setValidation(FormApp.createCheckboxValidation()
      .setHelpText('최대 3개까지 골라 주세요.').requireSelectAtMost(3).build())
    .setRequired(true);
  form.addMultipleChoiceItem()
    .setTitle('9. 새 리포트나 증권사 의견 변화(목표주가·전망 변경 등)를 늦게 알아서 아쉬웠던 적이 있나요?')
    .setChoiceValues(['자주 있다', '가끔 있다', '거의 없다', '전혀 없다'])
    .setRequired(true);
  const q10 = form.addMultipleChoiceItem()
    .setTitle('10. ChatGPT, NotebookLM 같은 AI 서비스로 리포트를 요약하거나 질문해 본 적이 있나요?')
    .setRequired(true);

  const pageAi = form.addPageBreakItem().setTitle('AI 서비스 사용 경험');
  form.addCheckboxItem()
    .setTitle('11. AI 서비스를 쓸 때 불편했던 점은? (모두 선택)')
    .setChoiceValues(['답변의 출처(어느 리포트, 몇 쪽)를 확인하기 어렵다', '틀리거나 지어낸 내용이 섞인다',
      '리포트 파일을 매번 직접 올려야 해서 번거롭다', '최신 리포트가 반영되지 않는다',
      '여러 증권사 리포트를 한꺼번에 비교하기 어렵다', '특별히 불편한 점은 없었다'])
    .showOtherOption(true);

  // ── 섹션 4. 필요한 기능 ─────────────────────────────────────────────
  const pageNeeds = form.addPageBreakItem().setTitle('필요한 기능');
  form.addGridItem()
    .setTitle('12. 다음 기능이 있다면 얼마나 필요하신가요?')
    .setHelpText('1 = 전혀 필요 없음, 5 = 매우 필요')
    .setRows(['질문하면 여러 리포트를 근거로 답하고, 출처(증권사·발간일·쪽)를 함께 보여 준다',
      '같은 주제에 대한 증권사별 의견 차이를 정리해 준다',
      '한 증권사의 전망이 시간에 따라 어떻게 바뀌었는지 보여 준다',
      '관심 주제(예: HBM, 관세)에 새 리포트가 나오면 알려 준다',
      '새 리포트 중 이전과 달라진 의미 있는 내용만 골라 요약해 준다'])
    .setColumns(['1', '2', '3', '4', '5'])
    .setRequired(true);
  form.addParagraphTextItem()
    .setTitle('13. 리포트나 투자 정보를 찾으면서 가장 불편했던 경험을 자유롭게 적어 주세요.');

  // ── 섹션 이동 규칙(페이지를 모두 만든 뒤에 지정) ─────────────────────
  const go = FormApp.PageNavigationType;
  q1.setChoices([
    q1.createChoice('현재 투자하고 있다', go.CONTINUE),
    q1.createChoice('예전에 해 본 적이 있다', go.CONTINUE),
    q1.createChoice('투자 경험은 없지만 금융·경제를 공부하고 있다', go.CONTINUE),
    q1.createChoice('둘 다 해당하지 않는다', go.SUBMIT),   // 대상이 아니면 바로 제출(종료)
  ]);
  q10.setChoices([
    q10.createChoice('있다', pageAi),
    q10.createChoice('없다', pageNeeds),                  // 11번 건너뜀
  ]);

  Logger.log('편집 링크: ' + form.getEditUrl());
  Logger.log('응답 링크(모집 글에 넣을 주소): ' + form.getPublishedUrl());
}
